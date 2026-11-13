"""ovo-100 stage 2 (Qwen3.5-2B via MEMC_MODEL, WeMM-Embedding-2B tiles): train a projector from scratch inside the real system.
Stream = stream100 (base layout M100_FAC) at the detail budget(s) --budgets; segment section 512 entries per layer, 10 per segment
(<|vision_start|> + 8 soft tokens + <|vision_end|>), written at the end of each 30-s tile by a side forward from the CURRENT stream state
(stream restored); merged group = mean of its tiles' KV (smallest-summed-count adjacent merge). Per step, one training stream, two reads:
 (1) content term: detail store + recent window masked; the full prompt prefix (KV + DeltaNet/conv state after it) + the merged groups that
     contain a tile overlapping the stream's own evidence clip; target = Qwen3.5-2B reading the raw evidence clip alone (results/r100/clip):
     description token KL (teacher's greedy description, top-64, teacher-forced) + normalised hidden distance at the answer-suffix tokens of
     the full-attention layers + 0.5 x option KL, over the questions about the evidence video.
 (2) non-interference term: full system (detail store + section + window), the stream's 20 questions; target = full-KV Qwen3.5-2B on the
     same stream: hidden distance + 0.5 x option KL.
 loss = (1) + (2); no answer CE. Exact gradient through the stream-time write as ovo-99 (stored per-tile stream states, recomputed side
 forwards). Resumable."""
import os, sys, json, time, math, random, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=120); ap.add_argument('--ntrain', type=int, default=60)
ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--lam', type=float, default=0.5); ap.add_argument('--budgets', default='8192')
ap.add_argument('--out', default='results/r100/train'); ap.add_argument('--wc', type=float, default=1.0)
ap.add_argument('--save_every', type=int, default=5); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--seed', type=int, default=99)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m100lib import *
import memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND; CAPSEG, GWS = 512, 10; GMAX = CAPSEG // GWS
OUT = f'{B}/{args.out}'; os.makedirs(OUT, exist_ok=True); CD = f'{B}/results/r100/cache'; TD = f'{B}/results/r100/tiles'; KD = f'{B}/results/r100/clip'
DATA = json.load(open(f'{B}/results/r99/data.json')); TR = [o for o in DATA if o['split'] == 'train'][:(1 if args.smoke else args.ntrain)]   # smoke: the first training stream
BUDS = [int(x) for x in args.budgets.replace(':', ',').split(',') if x]   # ':' separator (sbatch --export splits on ',')
random.seed(args.seed); torch.manual_seed(args.seed)
VIS_RMS = float(np.mean([json.load(open(f"{KD}/{o['stream']}.json"))['vis_rms'] for o in TR if os.path.exists(f"{KD}/{o['stream']}.json")]))
proj = Proj100(VIS_RMS).to(DEV); print('VIS_RMS', VIS_RMS, 'proj params', sum(p_.numel() for p_ in proj.parameters()), flush=True)
pq = torch.tensor(proc.tokenizer.encode(pre_q, add_special_tokens=False), device=DEV); QMP = len(pq) - 1
DESC = ('Describe what happens in this video clip in detail: the people and objects, what they do and in what order, '
        'and the setting. Write one paragraph of about 120 words.')
DP = proc.tokenizer.encode('\n' + DESC + post_q, add_special_tokens=False)
def desc_kl(h, rec):
    n = len(rec['gen']); lq = torch.log_softmax(model.lm_head(h[len(DP) - 1:len(DP) - 1 + n]).float(), -1)
    tid = rec['tid'][:n].long().to(DEV); tlp = rec['tlp'][:n].float().to(DEV); pt = torch.softmax(tlp, -1)
    return (pt * (torch.log_softmax(tlp, -1) - lq.gather(1, tid))).sum(-1).mean()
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
    T = torch.load(f"{CD}/{o['stream']}_teach.pt"); KR = torch.load(f"{KD}/{o['stream']}.pt")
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
    t1 = time.time(); cache, lay, st = stream100(S, seed, VCc, nsched, nsec, hook=hook); tim['stream'] = round(time.time() - t1, 1)
    del VCc; torch.cuda.empty_cache()
    G = groups_for(nT); T30 = [(int(a), int(b)) for a, b in z['tiles']]
    evt = {t for t, (a, b) in enumerate(T30) if any(a < k1 and b > k0 for k0, k1 in KR['ev_chunks'])}; gev = [g for g, mm in enumerate(G) if evt & set(mm)]
    RK = {li: torch.cat([RAW[t][li][0] for t in range(nT)], 0).detach().requires_grad_(train) for li in FULL}
    RV = {li: torch.cat([RAW[t][li][1] for t in range(nT)], 0).detach().requires_grad_(train) for li in FULL}
    t1 = time.time(); c0 = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    ch = cq = ck = cd = 0.0; cr = 0; nqc = len(KR['Q']); Gev = [G[g] for g in gev]
    with torch.set_grad_enabled(train):
        E, BZ = section_from(RK, RV, Gev); hseq = qpass_seq(c0, mp, torch.tensor(DP + KR['gen'][:-1], device=DEV), E, BZ); d_ = desc_kl(hseq, KR)
        if train: (args.wc * d_).backward()
        cd = float(d_)
    for x in KR['Q']:
        with torch.set_grad_enabled(train):
            E, BZ = section_from(RK, RV, Gev); lg, H = qpass(c0, mp, x['sid'].to(DEV), E, BZ); h_ = hid_dist(H, x['H'].to(DEV)); k_ = kl5(lg, x['lg'].to(DEV))
            if train: (args.wc * (h_ + args.lam * k_) / nqc).backward()
        ch += float(h_) / nqc; ck += float(k_) / nqc; cr += int(int(lg.argmax()) == x['q']['gt'])
    with torch.no_grad():
        l0 = [qpass(c0, mp, x['sid'].to(DEV))[0] for x in KR['Q']]; cr0 = sum(int(int(a.argmax()) == x['q']['gt']) for a, x in zip(l0, KR['Q']))
    del c0
    lh = lk = lh0 = lk0 = 0.0; nq = len(T); p0 = []; p1 = []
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
    rec = dict(stream=o['stream'], bud=bud, nC=nC, nT=nT, G=len(G), n_evgroups=len(gev), c_desc=cd, c_hd=ch, c_kl=ck, c_right=cr, c_right_qonly=cr0, c_n=nqc,
               c_right_clip=sum(int(int(x['lg'].argmax()) == x['q']['gt']) for x in KR['Q']), hd0=lh0, kl0=lk0, hd=lh, kl=lk, right0=sum(a == b for a, b in zip(p0, gt)), right=sum(a == b for a, b in zip(p1, gt)),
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
READY = lambda o: os.path.exists(f"{TD}/{o['stream']}.npz") and os.path.exists(f"{CD}/{o['stream']}_teach.pt") and os.path.exists(f"{KD}/{o['stream']}.pt")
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
