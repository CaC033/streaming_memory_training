"""ovo-104 stage 2: projector trained inside the real system on Vript streams (Qwen3.5-2B and WeMM-2B frozen). Per step one training
stream: B1-like stream (stream100, detail budget 8,192 per full-attention layer incl. the 1,024 recent window, segment section carved as
ovo-100: 512 entries, 10 per segment), soft tokens written into the section at the end of each 30-s segment by a side forward from the
CURRENT stream state (stream restored), as in evaluation. Read at the stream end with the detail store masked: prompt prefix + recent window
in the full-attention layers, DeltaNet state of the stream end, and only the target group's segment KV in the section; loss = mean token
cross-entropy of the group's Vript description (<= 200 tokens) after the description prompt, averaged over --ntgt groups per step.
Exact gradient through the stream-time write (stored per-segment stream states, side forwards recomputed with grad, as ovo-99/100).
Monitoring (no grad): same target read with a segment group from a different source video of the same stream, and with no segment.
Init from --init (stage 1 warm-up). Resumable."""
import os, sys, json, time, math, random, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=300); ap.add_argument('--ntrain', type=int, default=150); ap.add_argument('--ntgt', type=int, default=12)
ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--init', default='results/r104/warm/final.pt'); ap.add_argument('--out', default='results/r104/train')
ap.add_argument('--save_every', type=int, default=5); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--seed', type=int, default=104)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
OUT = f'{B}/{args.out}'; os.makedirs(OUT, exist_ok=True); random.seed(args.seed); torch.manual_seed(args.seed)
TR = [o for o in load_streams('train')[:args.ntrain] if os.path.exists(f"{TD4}/{o['stream']}.npz")][:(1 if args.smoke else None)]
proj = Proj100(json.load(open(f'{B}/results/r104/warm_smoke/vis_rms.json'))['vis_rms']).to(DEV) if args.init == 'scratch' else load_proj100(f'{B}/{args.init}'); proj.train(); print('init', args.init, 'VIS_RMS', proj.scale, 'train streams', len(TR), flush=True)
opt = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, args.steps))))))
def src_of(o, t):
    a = o['tiles'][t][0]; return next(j for j, sg in enumerate(o['segs']) if sg['k0'] <= a < sg['k1'])
def step_one(o, pairs, train=True, checks=None):
    tim = {}; t0 = time.time(); Bc = build_inp_pairs(pairs); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1)
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    z = np.load(f"{TD4}/{o['stream']}.npz"); W = torch.from_numpy(z['tile'].astype(np.float32)).to(DEV); kends = [int(k) for k in z['kend']]; nT = len(kends); assert nT == len(o['tiles'])
    G = groups_for(nT); ok = [g for g in range(len(G)) if len(target_ids(o, G[g])) > 8]; picks = sorted(random.sample(ok, min(args.ntgt, len(ok))))
    alt = {}
    for g in picks:   # monitoring: a group from a different source video of the same stream
        cand = [h for h in ok if src_of(o, G[h][0]) != src_of(o, G[g][0])]; alt[g] = random.choice(cand)
    need = sorted({t for g in picks for t in G[g]})
    proj.train(train); soft = proj(W); sd = soft.detach()
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS); seed = int(o['stream'][1:])
    SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    SNAP = {}; RAW = [None] * nT; TPOS = [None] * nT
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        snap = None
        if any(t in need for t in SIDE_AT[k]):
            snap = dict(kv={li: (cache.layers[li].keys.cpu(), cache.layers[li].values.cpu()) for li in FULL}, lin={i: (r.cpu(), cv.cpu()) for i, (r, cv) in st_lin.items()})
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            lm(inputs_embeds=torch.cat([EV[:1], sd[t], EV[1:]])[None], position_ids=p, past_key_values=cache, use_cache=True)
            RAW[t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
            for li in FULL:
                assert cache.layers[li].keys.shape[2] == N0[li] + GWS
                cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
            set_lin(cache, st_lin); TPOS[t] = mpn + 1
            if t in need: SNAP[t] = snap
    t1 = time.time(); cache, lay, st = stream100(S, seed, VCc, nsched, nsec, hook=hook); tim['stream'] = round(time.time() - t1, 1)
    del VCc; torch.cuda.empty_cache()
    RK = {li: torch.cat([RAW[t][li][0] for t in range(nT)], 0).detach().requires_grad_(train) for li in FULL}
    RV = {li: torch.cat([RAW[t][li][1] for t in range(nT)], 0).detach().requires_grad_(train) for li in FULL}
    set_kv(cache, masked_kv(cache, lay)); t1 = time.time(); ce = []; cw = []; cn = []
    for g in picks:
        tg = target_ids(o, G[g])
        with torch.set_grad_enabled(train):
            l = desc_ce(cache, mp, tg, *sec_mean(RK, RV, [G[g]]))
            if train: (l / len(picks)).backward()
        ce.append(float(l))
        with torch.no_grad():
            cw.append(float(desc_ce(cache, mp, tg, *sec_mean(RK, RV, [G[alt[g]]])))); cn.append(float(desc_ce(cache, mp, tg)))
    tim['reads'] = round(time.time() - t1, 1); gn = None
    if train:
        t1 = time.time(); sl = sd.clone().requires_grad_(True); tmpl = fwd(S, 0, P, None); maxd = 0.0
        for t in need:
            sn = SNAP[t]; set_kv(tmpl, {li: (sn['kv'][li][0].to(DEV), sn['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tmpl, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in sn['lin'].items()})
            N0 = {li: tmpl.layers[li].keys.shape[2] for li in FULL}; p = (TPOS[t] + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
            lm(inputs_embeds=torch.cat([EV[:1], sl[t], EV[1:]])[None], position_ids=p, past_key_values=tmpl, use_cache=True)
            outs, grads = [], []
            for li in FULL:
                Kn = tmpl.layers[li].keys[:, :, N0[li]:]; Vn = tmpl.layers[li].values[:, :, N0[li]:]
                if checks is not None: maxd = max(maxd, float((Kn.detach() - RAW[t][li][0]).abs().max()), float((Vn.detach() - RAW[t][li][1]).abs().max()))
                outs += [Kn, Vn]; grads += [RK[li].grad[t:t + 1], RV[li].grad[t:t + 1]]
            torch.autograd.backward(outs, grads)
        if checks is not None:
            checks['recompute_vs_pass1_kv_maxabs'] = maxd; checks['soft_grad_norm'] = float(sl.grad.norm())
            checks['grad_zero_outside_targets'] = all(float(RK[li].grad[[t for t in range(nT) if t not in need]].abs().max()) == 0.0 for li in FULL) if len(need) < nT else True
        soft.backward(sl.grad); gn = float(torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)); tim['recompute'] = round(time.time() - t1, 1)
        if checks is not None: checks['qwen_params_with_grad'] = sum(p_.grad is not None for p_ in model.parameters()); checks['proj_grad_norm'] = gn
    rec = dict(stream=o['stream'], nC=nC, nT=nT, G=len(G), ntgt=len(picks), ntiles_recomputed=len(need), ce=float(np.mean(ce)), ce_other_video_group=float(np.mean(cw)), ce_none=float(np.mean(cn)),
               own_lt_other=int(sum(a < b for a, b in zip(ce, cw))), gn=gn, budget=st['over_base_max'], sec=tim, total=round(time.time() - t0, 1), GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))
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
def nxt():
    global order
    if not order: order = list(TR); random.shuffle(order)
    return order.pop()
print('steps', args.steps, 'gpu', torch.cuda.get_device_name(0), flush=True)
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); o = nxt(); fut = EX.submit(decode_vript, o); t0 = time.time()
for step in range(start, (2 if args.smoke else args.steps + 1)):
    pairs = fut.result(); o_cur = o; o = nxt(); fut = EX.submit(decode_vript, o)
    CH = {} if args.smoke else None
    rec = step_one(o_cur, pairs, True, CH); del pairs
    opt.step(); opt.zero_grad(set_to_none=True); sched.step(); rec['step'] = step; rec['lr'] = sched.get_last_lr()[0]
    if CH is not None: rec['checks'] = CH
    print('STEP', json.dumps(rec), 'elapsed', round(time.time() - t0), flush=True); open(f'{OUT}/log.jsonl', 'a').write(json.dumps(rec) + '\n')
    if step % args.save_every == 0 or step == args.steps: save_state(step)
    if step % 50 == 0: torch.save(dict({k: v.detach().to(torch.bfloat16).cpu() for k, v in proj.state_dict().items()}, VIS_RMS=torch.tensor(proj.scale)), f'{OUT}/step{step}.pt')   # kept, never overwritten
if not args.smoke:
    torch.save(dict({k: v.detach().to(torch.bfloat16).cpu() for k, v in proj.state_dict().items()}, VIS_RMS=torch.tensor(proj.scale)), f'{OUT}/final.pt')
print('ALL_DONE', flush=True)
