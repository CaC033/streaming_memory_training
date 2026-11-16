"""ovo-128 gate training on the precomputed streams (m128p.py): only the question pass runs. Trained = the 48 gates g[layer, head] of the
separate-softmax segment read (m111g; zero start); everything else frozen (write side precomputed).
One update = one training stream, all its multiple-choice questions, original option order:
  loss = mean over questions of [ -log p_own(correct option) + wc * KL(p_other || p_none) ],  wc = 1
  p_* = softmax over the question's option letters (letter scores as m106lib.qa_read); own = section of the stream's own segments, other = section
  written from the partner stream's segments at the same stream state, none = no section (does not depend on the gates, no gradient).
AdamW on the gates only (lr 1e-2, no weight decay, as ovo-111/116), 10-update warm-up + cosine to 0.1 over all updates, gradient clipping 1.0.
Stream order: the precomputed streams in ovo-116's order, reshuffled every pass (random.Random(seed + pass)).
Validation every --val_every updates (and at 0 and the end): the 20 validation streams (matched budget), original option order, one read at a
time, none / own / other; de-duplicated to one row per question (an116.py rule); val_step<N>.pt (gate tensor) saved at every validation point;
state.pt for resume every 10 updates."""
import os, sys, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='results/r128/train'); ap.add_argument('--npairs', type=int, default=50); ap.add_argument('--updates', type=int, default=400); ap.add_argument('--val_every', type=int, default=50)
ap.add_argument('--lr', type=float, default=1e-2); ap.add_argument('--wc', type=float, default=1.0); ap.add_argument('--seed', type=int, default=128); ap.add_argument('--dn', default='auto'); ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--train_dir', default='results/r128/pre/train'); ap.add_argument('--val_dir', default='results/r128/pre/val')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m128lib import *
if args.dn == 'auto': args.dn = 'torch' if 'H100' in GPU else 'fla'
OUT = f'{B}/{args.out}'; os.makedirs(OUT, exist_ok=True); GP = MG.GATE['g']; assert GP.requires_grad and bool((GP == 0).all())
TRS = [s['target'] for s, p in train_pairs(args.npairs)[0]]; TRS = [t for t in TRS if os.path.exists(f'{B}/{args.train_dir}/{t}.pt')]
VLS = [s['target'] for s, p in val_streams()]; VLS = [t for t in VLS if os.path.exists(f'{B}/{args.val_dir}/{t}.pt')]; VDIR = args.val_dir
if args.smoke and not VLS: VLS = TRS[:2]; VDIR = args.train_dir
if not args.smoke: assert len(TRS) == 2 * args.npairs and len(VLS) == 20, (len(TRS), len(VLS))
NUPD = args.smoke or args.updates; LAM = lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, NUPD)))))
opt = torch.optim.AdamW([GP], lr=args.lr, weight_decay=0.0); sched = torch.optim.lr_scheduler.LambdaLR(opt, LAM)
RAM = {}
def get(dir_, t):
    k = (dir_, t)
    if k not in RAM: RAM[k] = torch.load(f'{B}/{dir_}/{t}.pt', map_location='cpu', weights_only=False)
    return load_pre(RAM[k])
def order_at(u): ep = u // len(TRS); o = list(TRS); random.Random(args.seed + ep).shuffle(o); return o[u % len(TRS)]
VNONE = {}
@torch.no_grad()
def validate(u):
    t0 = time.time(); rows = []
    for t in VLS:
        d, cache, SEC = get(VDIR, t)
        for q in d['qs']:
            x = mcq(QF[q['id']]); k = (t, q['id'])
            if k not in VNONE: VNONE[k] = rnd(sc_of(cache, d['mp'], x))
            r = dict(id=q['id'], target=t, stem=q.get('stem', t), is_target=q.get('is_target', 1), gt=x['gt'], none=VNONE[k], own=rnd(sc_of(cache, d['mp'], x, SEC['own'])), other=rnd(sc_of(cache, d['mp'], x, SEC['other']))); rows.append(r)
        del cache, SEC
    V = dedup(rows); c = {k: sum(int(np.argmax(r[k])) == r['gt'] for r in V) for k in ('none', 'own', 'other')}
    row = dict(step=u, rows=len(rows), n=len(V), **c, own_minus_other=c['own'] - c['other'], gate=[[round(float(v), 5) for v in g_] for g_ in GP.detach().cpu()], sec=round(time.time() - t0, 1), job=JOB, gpu=GPU)
    print('VAL', json.dumps(row), flush=True); open(f'{OUT}/val.jsonl', 'a').write(json.dumps(row) + '\n'); json.dump(V, open(f'{OUT}/val_rows_step{u}.json', 'w'))
    torch.save({'gate.g': GP.detach().float().cpu().clone(), 'step': u}, f'{OUT}/val_step{u}.pt'); torch.cuda.empty_cache()
SP = f'{OUT}/state.pt'; upd = 0
def save_state(): torch.save(dict(gate=GP.detach().cpu().clone(), opt=opt.state_dict(), sched=sched.state_dict(), upd=upd), SP + '.tmp'); os.replace(SP + '.tmp', SP)
if os.path.exists(SP):
    st_ = torch.load(SP, map_location='cpu', weights_only=False)
    with torch.no_grad(): GP.copy_(st_['gate'].to(DEV))
    opt.load_state_dict(st_['opt']); sched.load_state_dict(st_['sched']); upd = st_['upd']; print('RESUMED upd', upd, flush=True)
print('train streams', len(TRS), 'val streams', len(VLS), 'updates', NUPD, 'gpu', GPU, 'dn', args.dn, 'job', JOB, flush=True)
done_val = {json.loads(l)['step'] for l in open(f'{OUT}/val.jsonl')} if os.path.exists(f'{OUT}/val.jsonl') else set()
if upd == 0 and 0 not in done_val: validate(0)
while upd < NUPD:
    t0 = time.time(); t = order_at(upd); d, cache, SEC = get(args.train_dir, t); tl = time.time() - t0; qs = d['qs']; nq = len(qs); o = dict(ce=[], kl=[], own=[], other=[], none=[])
    for q in qs:
        x = mcq(QF[q['id']]); gt = x['gt']
        with torch.no_grad(): ln0 = sc_of(cache, d['mp'], x).log_softmax(-1)
        set_dn(args.dn)
        try:
            so = sc_of(cache, d['mp'], x, SEC['own']); sx = sc_of(cache, d['mp'], x, SEC['other']); lo = so.log_softmax(-1); lx = sx.log_softmax(-1)
            ce = -lo[gt]; kl = (lx.exp() * (lx - ln0)).sum(); ((ce + args.wc * kl) / nq).backward()
        finally: set_dn('fla')
        o['ce'].append(float(ce)); o['kl'].append(float(kl)); o['own'].append(int(int(so.argmax()) == gt)); o['other'].append(int(int(sx.argmax()) == gt)); o['none'].append(int(int(ln0.argmax()) == gt))
    gn = float(torch.nn.utils.clip_grad_norm_([GP], 1.0)); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); upd += 1; del cache, SEC
    g = GP.detach(); r = dict(upd=upd, target=t, bud=d.get('bud'), nq=nq, ce=float(np.mean(o['ce'])), kl=float(np.mean(o['kl'])), own=sum(o['own']), other=sum(o['other']), none=sum(o['none']), gn=gn, lr=sched.get_last_lr()[0],
                             gate_absmax_per_layer=[round(float(v), 4) for v in g.abs().max(1).values], gate_mean_per_layer=[round(float(v), 4) for v in g.mean(1)], sec_load=round(tl, 2), sec=round(time.time() - t0, 2), gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB)
    print('UPD', json.dumps(r), flush=True); open(f'{OUT}/log.jsonl', 'a').write(json.dumps(r) + '\n')
    if upd % 10 == 0 or upd == NUPD: save_state()
    if (upd % args.val_every == 0 or upd == NUPD) and upd not in done_val: validate(upd)
torch.save({'gate.g': GP.detach().float().cpu().clone(), 'step': upd}, f'{OUT}/final.pt')
print('TRAIN_DONE128', upd, flush=True); sys.stdout.flush(); os._exit(0)
