"""ovo-79 (2026-11-05): upper bound of 'fine path + all tokens of the evidence segment' at small budgets. No training.
Per video, one job step: per budget M in {8192, 2048, 1024} (recent window 1024 at 8192, M/4 otherwise = ovo-75 rule), the fine path is
streamed (ovo-75 stream75 mode 'H' operations via m78.stream78, same seed) with a stash of K/V of the tracked segments' tokens.
Segments per question as ovo-78 (own = evidence widened to >= 16 s / centre-cropped to <= 60 s; ctrl = same length, same video, >= 30 s
away from the evidence). Reads (question at the video end, same SDPA wrapper as m75 reads): B = fine store; +seg = fine store + every
token of the own segment as encoded in this stream, each KV head gets the segment tokens it does not already hold (its own copies are kept,
the duplicate appended copies are masked per head); +ctrl = same with the control segment. Saves answer scores and option-token mean states.
Smoke: replays the r75 fine baseline (M 2048 / 1024) and checks a fully-masked insert equals B."""
import os, sys, json, time, math, argparse, copy
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--videos', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--nq', type=int, default=128); ap.add_argument('--seed_index', default='r47_seed_index.json')
ap.add_argument('--budgets', default='8192,2048,1024')
ap.add_argument('--segmin', type=int, default=16); ap.add_argument('--segmax', type=int, default=60); ap.add_argument('--gap', type=int, default=30)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m78lib import *
import m78lib
import torch, numpy as np
OD = os.path.abspath(args.outdir); os.makedirs(f'{OD}/v', exist_ok=True)
SEL = json.load(open(args.qsel)); VALL = SEL['videos']; SIDX = json.load(open(args.seed_index))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
if args.videos: vids = args.videos.split(',')
elif args.smoke: vids = [sorted(VALL, key=lambda v: need[v])[0]]
else: vids = assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
BUD = [int(b) for b in args.budgets.split(',')]
# per-head key mask for reads: KM[li] = (Hk, n_context) bool, True = drop (duplicate appended copies)
KM = {}
_att78 = m78lib.attn78
def attn79(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if not (BST['on'] and li in KM): return _att78(module, query, key, value, attention_mask, **kw)
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk = query.shape[1], key.shape[1]
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    m = torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > nc + i, float('-inf'))[None, None].repeat(1, Hq, 1, 1)
    km = KM[li]; assert km.shape == (Hk, nc), (km.shape, Hk, nc)
    m[0, :, :, :nc] = m[0, :, :, :nc].masked_fill(km.repeat_interleave(Hq // Hk, 0)[:, None, :], float('-inf'))
    sc_ = kw.get('scaling', getattr(module, 'scaling', None)); BST['calls'] += 1
    return m78lib._sdpa(module, query, key, value, m, dropout=0.0, scaling=sc_, is_causal=False)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn79
def att_(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def seg_own(x, nC):
    a, b = float(x['ev_a']), float(x['ev_b']); lo, hi = min(a, b), max(a, b)
    s0 = max(0, min(nC - 1, int(math.floor(lo)))); s1 = max(s0 + 1, min(nC, int(math.ceil(hi))))
    L = s1 - s0
    if L < args.segmin and nC >= args.segmin:
        c = (s0 + s1) / 2.0; s0 = max(0, min(nC - args.segmin, int(round(c - args.segmin / 2.0)))); s1 = s0 + args.segmin
    elif L > args.segmax:
        c = (s0 + s1) // 2; s0 = c - args.segmax // 2; s1 = s0 + args.segmax
    return s0, s1
def seg_ctrl(s0, s1, x, nC):
    L = s1 - s0; ea = int(math.floor(min(x['ev_a'], x['ev_b']))); eb = int(math.ceil(max(x['ev_a'], x['ev_b'])))
    for lo, hi in ((ea - args.gap, eb + args.gap), (s0 - args.gap, s1 + args.gap)):
        for j in range(400):
            t = (s0 + nC // 2 + j * 97) % (nC - L + 1)
            if t + L <= lo or t >= hi: return (t, t + L), int(lo == ea - args.gap)
    return ((0, L) if s0 >= L else (nC - L, nC)), -1
NKV = None
m78ns = globals()
@torch.no_grad()
def stream78(S, seed, VCc, nsched, WN, starts, track):
    """ovo-75 stream75 mode 'H' (identical operations) + DeltaNet snapshots at `starts` and K/V/score stash for `track` chunks."""
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; C = len(FULL) * NKV
    cache = fwd(S, 0, P, None)
    tok = torch.arange(P, device=DEV)[None].repeat(C, 1); use = torch.zeros(C, P, device=DEV); scr = torch.zeros(C, P, device=DEV)
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV); nold = 0; nev = 0; deficit = 0
    SNAP, STASH = {}, {}
    def stash(kk, m, sc_):
        STASH[kk] = dict(K={li: cache.layers[li].keys[:, :, m].cpu() for li in FULL}, V={li: cache.layers[li].values[:, :, m].cpu() for li in FULL},
                         sc=sc_[:, m].cpu(), tp=tok[0, m].cpu())
    for k in range(nC):
        if k in starts: SNAP[k] = {i: (r.cpu(), cv.cpu()) for i, (r, cv) in lin_states(cache).items()}
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        tok = torch.cat([tok, torch.arange(a, b, device=DEV)[None].expand(C, -1)], 1)
        use = torch.cat([use, torch.zeros(C, L, device=DEV)], 1); scr = torch.cat([scr, torch.zeros(C, L, device=DEV)], 1)
        kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        H = CAP['H']; mrec = (kind == 2) & (chk != k); nm_ = int(mrec.sum())
        for j, li in enumerate(FULL):
            a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys)
            if nm_: use[j * NKV:(j + 1) * NKV, mrec] += a_[:, :, mrec].sum(1).view(NKV, -1, nm_).sum(1)
            del a_
        while True:
            rec = kind == 2; rchunks = torch.unique(chk[rec])
            if int(rec.sum()) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); m = rec & (chk == kk); kind[m] = 1; nf = int(m.sum())
            scr[:, m] = use[:, m]
            if kk in track: stash(kk, m, scr)
            nold += nf
        nrec = int((kind == 2).sum()); assert bool((kind[P:P + nold] == 1).all()) and bool((kind[P + nold:] == 2).all())
        cap_old = max(0, nsched[k] - P - nrec)
        if nold > cap_old:
            N = kind.shape[0]; sc = scr[:, P:P + nold]
            ki = sc.topk(cap_old, dim=1).indices.sort(1).values
            full = torch.cat([torch.arange(P, device=DEV)[None].expand(C, -1), ki + P, torch.arange(P + nold, N, device=DEV)[None].expand(C, -1)], 1)
            for j, li in enumerate(FULL):
                Lr = cache.layers[li]; ix = full[j * NKV:(j + 1) * NKV][None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
            tok = tok.gather(1, full); use = use.gather(1, full); scr = scr.gather(1, full)
            kind = torch.cat([kind[:P], torch.ones(cap_old, dtype=torch.int8, device=DEV), kind[P + nold:]]); chk = torch.cat([chk[:P], torch.full((cap_old,), -2, dtype=torch.long, device=DEV), chk[P + nold:]])
            nold = cap_old; nev += 1
        deficit += max(0, nsched[k] - kind.shape[0])
        assert cache.layers[FULL[0]].keys.shape[2] == kind.shape[0] == tok.shape[1]
    nlate = 0
    for kk in sorted(track):
        if kk not in STASH:
            m = (kind == 2) & (chk == kk); assert bool(m.any()), kk; stash(kk, m, use); nlate += 1
    rs = int(tok[0, P + nold]); assert bool((tok[0, P + nold:] == torch.arange(rs, S['spans'][-1][1], device=DEV)).all())
    return cache, tok, rs, dict(nold=nold, deficit=deficit, n_evict_steps=nev, n_entries_end=int(tok.shape[1]), stash_recent_end=nlate), SNAP, STASH
def cpu_full(v):
    V = Vid(v, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return Bc
def seg_entries(STASH, s0, s1, tokf):
    """all tokens of chunks [s0, s1) as stashed; per (layer j, head h): which of them the store already holds (to mask)."""
    ks = list(range(s0, s1)); tp = torch.cat([STASH[c]['tp'] for c in ks]); C = tokf.shape[0]
    E = {li: (torch.cat([STASH[c]['K'][li] for c in ks], 2), torch.cat([STASH[c]['V'][li] for c in ks], 2)) for li in FULL}
    inst = torch.stack([torch.isin(tp, tokf[r]) for r in range(C)])          # (C, n) True = already in that head's store
    return E, inst
@torch.no_grad()
def read_ins(cache, mp, qi, E, inst):
    N0 = cache.layers[FULL[0]].keys.shape[2]; orig = with_entries(cache, E)
    for j, li in enumerate(FULL): KM[li] = torch.cat([torch.zeros(NKV, N0, dtype=torch.bool, device=DEV), inst[j * NKV:(j + 1) * NKV].to(DEV)], 1)
    try: return read78(cache, mp, qi['sid'], qi['tsp'])
    finally: KM.clear(); set_kv(cache, orig)
def one_video(v, Bc):
    global NKV
    t0 = time.time(); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); mp = maxpos(S, nC - 1); P = S['P']; tim = {}
    seed = 0 * 100003 + int(SIDX[v]); qs = qof(v)
    if args.smoke: qs = qs[:args.smoke]
    NKV = fwd(S, 0, P, None).layers[FULL[0]].keys.shape[1]; m78ns['NKV'] = NKV
    QI = {}
    for i in qs:
        x = QALL[i]; o_ = seg_own(x, nC); c_, cfl = seg_ctrl(*o_, x, nC); sid = suffix(x, post_q)
        QI[i] = dict(own=o_, ctrl=c_, ctrl_clear_of_evidence=cfl, sid=sid, tsp=opt_spans(x, sid), R={})
    track = {k for i in qs for s in (QI[i]['own'], QI[i]['ctrl']) for k in range(*s)}
    t1 = time.time(); VCc = {}
    for i0 in range(0, nC, args.block):
        ks = list(range(i0, min(i0 + args.block, nC))); visb(S, ks)
        for k in ks: VCc[k] = S['VC'].pop(k).cpu()
    tim['vision'] = round(time.time() - t1, 1); ends = [S['spans'][k][1] for k in range(nC)]
    R75 = {}; f75 = f'results/r75/v/{v}.jsonl'
    if os.path.exists(f75): R75 = {r['id']: r['R'] for r in map(json.loads, open(f75)) if r['kind'] == 'q'}
    CMP = {}; INF = {}
    for M in BUD:
        W = 1024 if M == 8192 else M // 4; t1 = time.time()
        cache, tokf, rs, st, _, STASH = stream78(S, seed, VCc, [min(M, e) for e in ends], W, set(), track); tokc = tokf.cpu(); tim[f'stream{M}'] = round(time.time() - t1, 1)
        t1 = time.time(); nadd = []
        for i in qs:
            qi = QI[i]; lg, opt = read78(cache, mp, qi['sid'], qi['tsp']); qi['R'][f'B{M}'] = (lg, opt)
            for role in ('own', 'ctrl'):
                E, inst = seg_entries(STASH, *qi[role], tokc); qi['R'][f'{role}{M}'] = read_ins(cache, mp, qi, E, inst)
                nadd.append(float((~inst).float().sum(1).mean()))
                if args.smoke and role == 'own' and i == qs[0]:
                    lgz = read_ins(cache, mp, qi, E, torch.ones_like(inst))[0]; print('  CHECK fully-masked insert vs B, max|dlg|', M, float((lgz - lg).abs().max()), flush=True)
            k75 = f'H{M}'
            if i in R75 and k75 in R75[i]: CMP.setdefault(M, []).append((float((lg - torch.tensor(R75[i][k75]['lg'])).abs().max()), int(lg.argmax()) == int(np.argmax(R75[i][k75]['lg']))))
        tim[f'reads{M}'] = round(time.time() - t1, 1); INF[M] = dict(st, W=W, added_per_head_mean=round(float(np.mean(nadd)), 1))
        del cache, STASH; torch.cuda.empty_cache()
    cmp = {M: dict(n=len(c), max_abs=max(a for a, _ in c), bitwise=sum(a == 0 for a, _ in c), argmax_agree=sum(b for _, b in c)) for M, c in CMP.items()}
    rows = []
    for i in qs:
        qi = QI[i]; x = QALL[i]
        rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], ev=[x['ev_a'], x['ev_b']], own=list(qi['own']), ctrl=list(qi['ctrl']), ctrl_clear=qi['ctrl_clear_of_evidence'],
                         lg={k: [round(float(u), 4) for u in r[0]] for k, r in qi['R'].items()}))
    np.savez(f'{OD}/v/{v}_opt.npz', ids=np.array(qs), conds=np.array(sorted(QI[qs[0]]['R'])), opt=np.stack([np.stack([QI[i]['R'][k][1].numpy() for k in sorted(QI[qs[0]]['R'])]) for i in qs]))
    vrow = dict(kind='video', video=v, nC=nC, sec=tim, info=INF, cmp_r75=cmp, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), smoke=args.smoke)
    f = f'{OD}/v/{v}.jsonl'
    with open(f + '.tmp', 'w') as fo:
        for r_ in rows: fo.write(json.dumps(r_) + '\n')
        fo.write(json.dumps(vrow) + '\n')
    os.replace(f + '.tmp', f)
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in sorted(rows[0]['lg'])}
    print(v, 'chunks', nC, 'q', len(qs), 'times', tim, 'total', round(time.time() - t0, 1), 'GB', vrow['gb_peak'], 'right', right, 'cmp_r75', cmp, 'info', INF, flush=True)
    del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, 'budgets', BUD, flush=True)
from concurrent.futures import ThreadPoolExecutor
todo = [v for v in vids if not os.path.exists(f'{OD}/v/{v}.jsonl')]
EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(cpu_full, todo[0])} if todo else {}
for j, v in enumerate(todo):
    Bc = fut.pop(v).result()
    if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(cpu_full, todo[j + 1])
    one_video(v, Bc); del Bc
print('ALL_DONE', flush=True)
