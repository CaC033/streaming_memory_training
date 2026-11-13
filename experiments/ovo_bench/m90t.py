"""ovo-90 training: projector (init ovo-85 distill, head adapted to m tokens) + 8 per-layer segment logit biases (init 0); Qwen frozen.
Student = cached carved B1 snapshot + segment section (isolated KV of each WeMM window's m soft tokens, K re-rotated to the window's
stream position, adjacent merge to cap 512 entries per layer, log(count) bias + trainable per-layer bias); question pass only.
Loss per question = normalised hidden-state distance to the full-KV teacher (8 full-attention layer outputs, all answer-suffix tokens)
+ lam * KL(teacher letters || student letters). No ground-truth answer loss. One stream (its 20 questions) per step."""
import os, sys, json, time, argparse, random
ap = argparse.ArgumentParser()
ap.add_argument('--ntrain', type=int, default=100); ap.add_argument('--eval', default='heldout'); ap.add_argument('--m', type=int, default=8)
ap.add_argument('--steps', type=int, default=300); ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--blr', type=float, default=1e-2)
ap.add_argument('--lam', type=float, default=0.5); ap.add_argument('--eval_every', type=int, default=50); ap.add_argument('--out', required=True)
ap.add_argument('--cache', default='results/r90/cache'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--save', type=int, default=0)
ap.add_argument('--steps0', type=int, default=0); ap.add_argument('--seg', default='tiles'); ap.add_argument('--stop', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
CAPSEG = 512; OUT = f'{B}/{args.out}'; os.makedirs(OUT, exist_ok=True); CD = f'{B}/{args.cache}'
DATA = json.load(open(f'{B}/results/r90/data.json')); TR = [o for o in DATA if o['split'] == 'train'][:args.ntrain]
EV = [o for o in DATA if o['split'] == 'heldout'] if args.eval == 'heldout' else TR
random.seed(args.seed); torch.manual_seed(args.seed)
ZW = {}
def wins(o):
    W = []
    for w in o['wins']:
        f = w['file']; ZW.setdefault(f, np.load(f'{B}/results/r85/wemm/{f}')['wvec']); W.append(ZW[f][w['row']].astype(np.float32))
    return np.stack(W)
MEM = {}
def load(o):
    s = o['stream']
    if s not in MEM:
        sn = torch.load(f'{CD}/{s}_snap.pt'); T = torch.load(f'{CD}/{s}_teach.pt')
        if args.seg == 'tiles':       # fixed 30-s stream tiles (results/r90/tiles), placed after each tile's last chunk
            z = np.load(f'{B}/results/r90/tiles/{s}.npz'); W = z['tile'].astype(np.float32); sn['tpos'] = [sn['mpk'][int(k)] + 1 for k in z['kend']]
        else: W = wins(o); assert len(sn['tpos']) == len(W)
        MEM[s] = dict(sn=sn, T=T, W=torch.from_numpy(W), groups=merge_groups(W, CAPSEG // args.m))
    return MEM[s]
CACHE = {'c': None}
def to_gpu(d):
    sn = d['sn']
    if CACHE['c'] is None:
        with torch.no_grad(): CACHE['c'] = lm(input_ids=sn['pre'][None].to(DEV), position_ids=torch.arange(sn['P'], device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    c = CACHE['c']; set_kv(c, {li: (sn['K'][li].to(DEV, non_blocking=True), sn['V'][li].to(DEV, non_blocking=True)) for li in FULL})
    set_lin(c, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in sn['lin'].items()}); return c
proj = load_proj(f'{B}/results/r85/ckpt/abl_distill.pt', args.m); bvec = torch.zeros(NL8, device=DEV, requires_grad=True)
opt = torch.optim.AdamW([dict(params=list(proj.parameters()), lr=args.lr, weight_decay=0.01), dict(params=[bvec], lr=args.blr, weight_decay=0.0)])
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, args.steps))))))
def sec_for(d, train):
    proj.train(train); soft = proj(d['W'].to(DEV)); kv = iso_kv(soft, d['sn']['pre'].to(DEV), torch.tensor(d['sn']['tpos'], device=DEV))
    return section(kv, d['groups'], bvec)
NOSEG = {}
@torch.no_grad()
def evaluate(step, final=False):
    t0 = time.time(); R_ = []; proj.eval()
    for o in EV:
        d = load(o); c = to_gpu(d); E, BZ = sec_for(d, False); sn = d['sn']
        for qi, (q, t) in enumerate(zip(o['questions'], d['T'])):
            sid = t['sid'].to(DEV); Ht = t['H'].to(DEV); lt = t['lg'].to(DEV); key = (o['stream'], qi)
            if key not in NOSEG:
                l0, H0 = qpass(c, sn['mp'], sid); NOSEG[key] = (float(hid_dist(H0, Ht)), float(kl5(l0, lt)), int(l0.argmax()), l0.cpu().tolist())
            l1, H1 = qpass(c, sn['mp'], sid, E, BZ)
            n0 = NOSEG[key]; R_.append(dict(stream=o['stream'], qi=qi, role=q['role'], gt=q['gt'], teacher=int(lt.argmax()), hd0=n0[0], kl0=n0[1], p0=n0[2],
                                            hd1=float(hid_dist(H1, Ht)), kl1=float(kl5(l1, lt)), p1=int(l1.argmax()), lg0=n0[3], lg1=l1.cpu().tolist(), lgt=lt.cpu().tolist()))
    f = lambda k: float(np.mean([r[k] for r in R_]))
    S_ = dict(step=step, n=len(R_), hd_noseg=f('hd0'), hd_seg=f('hd1'), kl_noseg=f('kl0'), kl_seg=f('kl1'),
              agree_noseg=float(np.mean([r['p0'] == r['teacher'] for r in R_])), agree_seg=float(np.mean([r['p1'] == r['teacher'] for r in R_])),
              right_teacher=int(sum(r['teacher'] == r['gt'] for r in R_)), right_noseg=int(sum(r['p0'] == r['gt'] for r in R_)), right_seg=int(sum(r['p1'] == r['gt'] for r in R_)),
              bias=[round(float(x), 4) for x in bvec], sec=round(time.time() - t0, 1))
    print('EVAL', json.dumps(S_), flush=True); open(f'{OUT}/eval.jsonl', 'a').write(json.dumps(S_) + '\n')
    with open(f'{OUT}/perq_step{step}.jsonl', 'w') as fo:
        for r in R_: fo.write(json.dumps(r) + '\n')
    return S_
print('train streams', len(TR), 'eval', args.eval, len(EV), 'm', args.m, 'gpu', torch.cuda.get_device_name(0), flush=True)
open(f'{OUT}/args.json', 'w').write(json.dumps(vars(args)))
order = []; t0 = time.time(); start = 1; SP = f'{OUT}/state.pt'
if os.path.exists(SP):     # resume (preempted part): params, optimiser, schedule, sampling order and RNG states
    stt = torch.load(SP, map_location='cpu', weights_only=False); proj.load_state_dict(stt['proj']); bvec.data.copy_(stt['bvec'].to(DEV)); opt.load_state_dict(stt['opt']); sched.load_state_dict(stt['sched'])
    start = stt['step'] + 1; byid = {o['stream']: o for o in TR}; order = [byid[s] for s in stt['order']]; random.setstate(stt['py']); torch.set_rng_state(stt['cpu']); torch.cuda.set_rng_state(stt['cuda'])
    print('RESUMED at step', stt['step'], flush=True)
else: evaluate(0)
def save_state(step):
    torch.save(dict(proj=proj.state_dict(), bvec=bvec.detach().cpu(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, order=[o['stream'] for o in order],
                    py=random.getstate(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
for step in range(start, args.steps + 1):
    if args.stop and step > args.stop: break
    if not order: order = [o for o in TR]; random.shuffle(order)
    o = order.pop(); d = load(o); c = to_gpu(d); sn = d['sn']
    E, BZ = sec_for(d, True); lh, lk = 0.0, 0.0; nq = len(d['T'])
    for t in d['T']:
        lg, H = qpass(c, sn['mp'], t['sid'].to(DEV), E, BZ)
        h_ = hid_dist(H, t['H'].to(DEV)); k_ = kl5(lg, t['lg'].to(DEV)); ((h_ + args.lam * k_) / nq).backward(retain_graph=True)
        lh += float(h_) / nq; lk += float(k_) / nq
    gn = float(torch.nn.utils.clip_grad_norm_(list(proj.parameters()) + [bvec], 1.0)); opt.step(); opt.zero_grad(set_to_none=True); sched.step(); del E, BZ
    if step % 10 == 0: print('STEP', step, 'hd %.5f kl %.4f gn %.3f' % (lh, lk, gn), 'bias', [round(float(x), 3) for x in bvec], 'elapsed', round(time.time() - t0), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    if step % args.eval_every == 0 or step == args.steps: evaluate(step); save_state(step)
if args.save: torch.save(dict(proj={k: v.detach().to(torch.bfloat16).cpu() for k, v in proj.state_dict().items()}, VIS_RMS=proj.scale, bvec=bvec.detach().cpu(), m=args.m), f'{OUT}/final.pt')
print('ALL_DONE', flush=True)
