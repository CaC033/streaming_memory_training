"""ovo-99 stage 2: train the segment projector inside the real system (Qwen frozen; only the projector, init = ovo-97 KV-only projector).
Per step: one training stream (results/r99/data.json, ~55 min). Carved B1 stream at the detail budget (--budgets, one drawn per step),
segment section 512 entries per layer (10 per segment = <|vision_start|> + 8 soft tokens + <|vision_end|>), segment KV written at the end of
each 30-s tile by a side forward from the CURRENT stream state (ovo-98's write; stream restored), merge = adjacent pair with the smallest
summed count (a merged group = mean of its tiles' KV). The 20 questions read detail store + segment section + recent window (one softmax).
Gradient: pass 1 (no grad) stores the stream state at every tile end on CPU and the tile's segment KV; the questions are read with the
tile KV as leaves (loss = normalised hidden distance to the full-KV teacher over the answer-suffix tokens at the 8 full-attention layers
+ 0.5 x KL(teacher letters || student), mean over questions; no answer CE) -> dL/dKV per tile; pass 2 recomputes each tile's side forward
from its stored state with grad and back-propagates dL/dKV into the soft tokens -> projector. Resumable (state every --save_every steps)."""
import os, sys, json, time, math, random, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=120); ap.add_argument('--ntrain', type=int, default=60)
ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--lam', type=float, default=0.5); ap.add_argument('--budgets', default='8192')
ap.add_argument('--out', default='results/r99/train'); ap.add_argument('--init', default='results/r97/ckpt/kvonly_distill.pt')
ap.add_argument('--save_every', type=int, default=5); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--seed', type=int, default=99)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
import memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND; CAPSEG, GWS = 512, 10; GMAX = CAPSEG // GWS
OUT = f'{B}/{args.out}'; os.makedirs(OUT, exist_ok=True); CD = f'{B}/results/r99/cache'; TD = f'{B}/results/r99/tiles'
DATA = json.load(open(f'{B}/results/r99/data.json')); TR = [o for o in DATA if o['split'] == ('heldout' if args.smoke else 'train')][:(1 if args.smoke else args.ntrain)]   # smoke: one held-out stream (teacher + tiles exist)
BUDS = [int(x) for x in args.budgets.replace(':', ',').split(',') if x]   # ':' separator (sbatch --export splits on ',')
random.seed(args.seed); torch.manual_seed(args.seed)
proj = load_proj(f'{B}/{args.init}', 8)
opt = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, args.steps))))))
EV = EMB(torch.tensor([VSTART, VEND], device=DEV)).detach()
def groups_for(nT):
    G = []
    for t in range(nT):
        G.append([t])
        while len(G) > GMAX:
            cs = [len(G[i]) + len(G[i + 1]) for i in range(len(G) - 1)]; g_ = int(np.argmin(cs)); G[g_] = G[g_] + G[g_ + 1]; del G[g_ + 1]
    return G
def section_from(RK, RV, G):
    A = torch.zeros(len(G), RK[FULL[0]].shape[0], device=DEV)
    for g, mem in enumerate(G): A[g, mem] = 1.0 / len(mem)
    E = {}
    for li in FULL:
        n, NKV, m, d = RK[li].shape
        E[li] = (torch.einsum('gn,nhmd->hgmd', A, RK[li].float()).reshape(1, NKV, len(G) * m, d).to(torch.bfloat16),
                 torch.einsum('gn,nhmd->hgmd', A, RV[li].float()).reshape(1, NKV, len(G) * m, d).to(torch.bfloat16))
    return E, {li: torch.zeros(len(G) * GWS, device=DEV) for li in FULL}
def step_one(o, pairs, bud, train=True, checks=None):
    tim = {}; t0 = time.time(); Bc = build_inp_pairs(pairs); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1)
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    z = np.load(f"{TD}/{o['stream']}.npz"); W = torch.from_numpy(z['tile'].astype(np.float32)).to(DEV); kends = [int(k) for k in z['kend']]; nT = len(kends)
    T = torch.load(f"{CD}/{o['stream']}_teach.pt")
    proj.train(train); soft = proj(W); sd = soft.detach()
    nsched = [min(bud, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS); seed = int(o['stream'])
    SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    SNAP = [None] * nT; RAW = [None] * nT; TPOS = [None] * nT
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        snap = dict(kv={li: (cache.layers[li].keys.cpu(), cache.layers[li].values.cpu()) for li in FULL}, lin={i: (r.cpu(), cv.cpu()) for i, (r, cv) in st_lin.items()})
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            e = torch.cat([EV[:1], sd[t], EV[1:]])[None]
            lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
            RAW[t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
            for li in FULL:
                assert cache.layers[li].keys.shape[2] == N0[li] + GWS
                cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
            set_lin(cache, st_lin); SNAP[t] = snap; TPOS[t] = mpn + 1
    t1 = time.time(); cache, lay, st = stream90(S, seed, VCc, nsched, nsec, hook=hook); tim['stream'] = round(time.time() - t1, 1)
    del VCc; torch.cuda.empty_cache()
    G = groups_for(nT)
    RK = {li: torch.cat([RAW[t][li][0] for t in range(nT)], 0).detach().requires_grad_(train) for li in FULL}
    RV = {li: torch.cat([RAW[t][li][1] for t in range(nT)], 0).detach().requires_grad_(train) for li in FULL}
    t1 = time.time(); lh = lk = lh0 = lk0 = 0.0; nq = len(T); p0 = []; p1 = []
    for q, tq in zip(o['questions'], T):
        sid = tq['sid'].to(DEV); Ht = tq['H'].to(DEV); lt = tq['lg'].to(DEV)
        with torch.no_grad():
            l0, H0 = qpass(cache, mp, sid); lh0 += float(hid_dist(H0, Ht)) / nq; lk0 += float(kl5(l0, lt)) / nq; p0.append(int(l0.argmax()))
        with torch.set_grad_enabled(train):
            E, BZ = section_from(RK, RV, G); lg, H = qpass(cache, mp, sid, E, BZ)
            h_ = hid_dist(H, Ht); k_ = kl5(lg, lt)
            if train: ((h_ + args.lam * k_) / nq).backward()
        lh += float(h_) / nq; lk += float(k_) / nq; p1.append(int(lg.argmax()))
    tim['reads'] = round(time.time() - t1, 1); gn = None
    if train:
        t1 = time.time(); sl = sd.clone().requires_grad_(True); tmpl = fwd(S, 0, P, None); maxd = 0.0
        for t in range(nT):
            sn = SNAP[t]; set_kv(tmpl, {li: (sn['kv'][li][0].to(DEV), sn['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tmpl, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in sn['lin'].items()})
            N0 = {li: tmpl.layers[li].keys.shape[2] for li in FULL}; p = (TPOS[t] + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
            e = torch.cat([EV[:1], sl[t], EV[1:]])[None]
            lm(inputs_embeds=e, position_ids=p, past_key_values=tmpl, use_cache=True)
            outs, grads = [], []
            for li in FULL:
                Kn = tmpl.layers[li].keys[:, :, N0[li]:]; Vn = tmpl.layers[li].values[:, :, N0[li]:]
                if checks is not None and t < 3: maxd = max(maxd, float((Kn.detach() - RAW[t][li][0]).abs().max()), float((Vn.detach() - RAW[t][li][1]).abs().max()))
                outs += [Kn, Vn]; grads += [RK[li].grad[t:t + 1], RV[li].grad[t:t + 1]]
            torch.autograd.backward(outs, grads); SNAP[t] = None
        if checks is not None: checks['recompute_vs_pass1_kv_maxabs_first3'] = maxd; checks['soft_grad_norm'] = float(sl.grad.norm())
        soft.backward(sl.grad); gn = float(torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)); tim['recompute'] = round(time.time() - t1, 1)
        if checks is not None:
            checks['qwen_params_with_grad'] = sum(p_.grad is not None for p_ in model.parameters()); checks['proj_grad_norm'] = gn
    gt = [q['gt'] for q in o['questions']]; tl = [int(t['lg'].argmax()) for t in T]
    rec = dict(stream=o['stream'], bud=bud, nC=nC, nT=nT, G=len(G), hd0=lh0, kl0=lk0, hd=lh, kl=lk, right0=sum(a == b for a, b in zip(p0, gt)), right=sum(a == b for a, b in zip(p1, gt)),
               right_t=sum(a == b for a, b in zip(tl, gt)), agree0=sum(a == b for a, b in zip(p0, tl)), agree=sum(a == b for a, b in zip(p1, tl)), gn=gn, budget=st['over_base_max'],
               sec=tim, total=round(time.time() - t0, 1), GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))
    del S, cache, RAW, SNAP, RK, RV; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return rec
SP = f'{OUT}/state.pt'; start = 1; order = []
if os.path.exists(SP) and not args.smoke:
    stt = torch.load(SP, map_location='cpu', weights_only=False); proj.load_state_dict(stt['proj']); opt.load_state_dict(stt['opt']); sched.load_state_dict(stt['sched'])
    start = stt['step'] + 1; byid = {o['stream']: o for o in TR}; order = [byid[s] for s in stt['order']]; random.setstate(stt['py']); torch.set_rng_state(stt['cpu']); torch.cuda.set_rng_state(stt['cuda'])
    print('RESUMED at step', stt['step'], flush=True)
def save_state(step):
    torch.save(dict(proj=proj.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, order=[o['stream'] for o in order],
                    py=random.getstate(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
print('train streams', len(TR), 'steps', args.steps, 'budgets', BUDS, 'gpu', torch.cuda.get_device_name(0), flush=True)
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1)
READY = lambda o: os.path.exists(f"{TD}/{o['stream']}.npz") and os.path.exists(f"{CD}/{o['stream']}_teach.pt")
def nxt():
    # streams whose tiles / teacher are not written yet are deferred to later in the epoch (training may start while they finish)
    global order
    while True:
        if not order: order = list(TR); random.shuffle(order)
        for _ in range(len(order)):
            o = order.pop()
            if READY(o): return o
            order.insert(0, o)
        time.sleep(60)
o = nxt(); fut = EX.submit(decode_stream, o); t0 = time.time()
for step in range(start, (2 if args.smoke else args.steps + 1)):
    pairs = fut.result(); o_cur = o; bud = random.choice(BUDS)
    o = nxt(); fut = EX.submit(decode_stream, o)
    CH = {} if args.smoke else None
    rec = step_one(o_cur, pairs, bud, True, CH); del pairs
    opt.step(); opt.zero_grad(set_to_none=True); sched.step(); rec['step'] = step; rec['lr'] = sched.get_last_lr()[0]
    if CH is not None: rec['checks'] = CH
    print('STEP', json.dumps(rec), 'elapsed', round(time.time() - t0), flush=True); open(f'{OUT}/log.jsonl', 'a').write(json.dumps(rec) + '\n')
    if step % args.save_every == 0 or step == args.steps: save_state(step)
if not args.smoke:
    torch.save(dict({k: v.detach().to(torch.bfloat16).cpu() for k, v in proj.state_dict().items()}, VIS_RMS=torch.tensor(proj.scale)), f'{OUT}/final.pt')
print('ALL_DONE', flush=True)
