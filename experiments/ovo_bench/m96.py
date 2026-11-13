"""ovo-96: where is segment content lost between "soft tokens fed right before the question" and "segment KV stored during the stream"?
LVBench 314 (ovo-51's 20 videos). Projector: ovo-85 abl_distill (m=8), no learned bias, no training. Detail store and recent window always
masked: the question sees the prompt prefix (ovo-85's: the full prompt text before the video; KV + DeltaNet/conv state after it) plus the level's segment content.
Evidence tiles = ovo-83 30-s tiles overlapping the question's ovo-83 'own' span (as ovo-85's evidence-tile insertion); other-video
control = the same tile indices of the next qsel51 video (cycled), as ovo-95. Each segment = <|vision_start|> + 8 soft tokens + <|vision_end|>.
  L1   prefix + segments as input right before the question (all 32 layers see them; positions right after the prefix)  [ovo-85 'evonly']
  L1s  the same in two passes (segment KV + DeltaNet state after the segments, then the question) - consistency check of the split
  L2   L1's segment KV in the 8 full-attention layers, DeltaNet/conv state reset to after-prefix
  L2b  DeltaNet/conv state after the segments kept, segment KV dropped from the full-attention layers
  L3   segment KV from the stream-time side forward (stream state at the tile's end, positions max+1..+10), not merged, evidence tiles
       only, DeltaNet prefix-only, question at the stream's end position (as ovo-95's masked read)
  L3p  L3's KV re-rotated to L2's positions (right after the prefix), question right after them
  L4   L3 merged under cap 512 (51 groups; adjacent pair with the smallest combined count, count-weighted mean, no bias; ovo-95 rule),
       groups containing an evidence tile read
  L4r  L4 with ovo-95's evidence definition (groups overlapping the raw evidence span) = ovo-95 mask_U_ev, for the within-job check
  q-only at the prefix position (L1/L2 positions) and at the stream-end position (L3/L4 positions).
  ovo95path_*: ovo-95's masked path (stream prefix = first P stream tokens), q-only and L4r, for the within-job check against ovo-95."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r96/v'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
import m90lib, memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); CAPSEG, GWS = 512, 10; GMAX = CAPSEG // GWS
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
P0 = load_proj(f'{B}/results/r85/ckpt/abl_distill.pt', 8); P0.eval()
class Sec:
    def __init__(s): s.G = []; s.n_merge = 0
    def add(s, kv, t):
        s.G.append(dict(K={li: kv[li][0] for li in FULL}, V={li: kv[li][1] for li in FULL}, c=1, tiles=[t]))
        while len(s.G) > GMAX:
            cs = [s.G[i]['c'] + s.G[i + 1]['c'] for i in range(len(s.G) - 1)]; g_ = int(np.argmin(cs)); a, b = s.G[g_], s.G[g_ + 1]; c1, c2 = a['c'], b['c']
            mg = lambda X, Y: ((c1 * X.float() + c2 * Y.float()) / (c1 + c2)).to(X.dtype)
            s.G[g_] = dict(K={li: mg(a['K'][li], b['K'][li]) for li in FULL}, V={li: mg(a['V'][li], b['V'][li]) for li in FULL}, c=c1 + c2, tiles=a['tiles'] + b['tiles']); del s.G[g_ + 1]; s.n_merge += 1
def catkv(items):
    E = {li: (torch.cat([x['K'][li] for x in items], 2), torch.cat([x['V'][li] for x in items], 2)) for li in FULL}
    return E, {li: torch.zeros(E[li][0].shape[2], device=DEV) for li in FULL}
@torch.no_grad()
def read_in(cache, pos0, embs, sid):
    """embs (segments, as input) + question appended to cache at positions pos0+1..; one pass; explicit-mask SDPA path (BST on, as ovo-85)."""
    st = lin_states(cache); orig = kv_of(cache); BST.update(on=True, calls=0)
    try:
        e = torch.cat(embs + [EMB(sid)])[None]; L = e.shape[1]; p = (pos0 + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True); return lscore(out.last_hidden_state[0, -1]).float().cpu()
    finally:
        BST['on'] = False; set_kv(cache, orig); set_lin(cache, st)
@torch.no_grad()
def seg_pass(cache, pos0, embs):
    """run the segments only; return their KV per full layer (1, NKV, n, d) and the DeltaNet/conv state after them; cache restored."""
    st = lin_states(cache); orig = kv_of(cache); N0 = {li: orig[li][0].shape[2] for li in FULL}; BST.update(on=True, calls=0)
    try:
        e = torch.cat(embs)[None]; L = e.shape[1]; p = (pos0 + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        kv = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}; ls = lin_states(cache)
        return kv, ls, L
    finally:
        BST['on'] = False; set_kv(cache, orig); set_lin(cache, st)
def qp(cache, mp, sid, E=None, lin=None):
    st = lin_states(cache)
    if lin is not None: set_lin(cache, lin)
    try:
        BZ = {li: torch.zeros(E[li][0].shape[2], device=DEV) for li in FULL} if E is not None else None
        return qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0].float().cpu()
    finally: set_lin(cache, st)
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    z = np.load(f'{B}/results/r83/v/{v}.npz'); T = [(int(a), int(b)) for a, b in z['tiles']]; keep = [t for t, (a, b) in enumerate(T) if b <= nC]; T = [T[t] for t in keep]
    Wo = z['tile'].astype(np.float32)[keep]; q83 = [int(u) for u in z['qids']]; own = z['own']
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; zu = np.load(f'{B}/results/r83/v/{u}.npz'); Wx = zu['tile'].astype(np.float32)[np.arange(len(T)) % len(zu['tile'])]
    kends = [b - 1 for a, b in T]; nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; seed = int(SIDX[v]); nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    with torch.no_grad(): SOFT = {'own': P0(torch.from_numpy(Wo).to(DEV)), 'oth': P0(torch.from_numpy(Wx).to(DEV))}
    del Wo, Wx
    RAW = {k: [None] * len(T) for k in SOFT}; SECS = {k: Sec() for k in SOFT}; TP = [None] * len(T); SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    EV = EMB(torch.tensor([VSTART, VEND], device=DEV)); seg_emb = lambda src, t: torch.cat([EV[:1], SOFT[src][t], EV[1:]])
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            TP[t] = mpn + 1
            for src in SOFT:
                lm(inputs_embeds=seg_emb(src, t)[None], position_ids=p, past_key_values=cache, use_cache=True)
                kv = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                set_lin(cache, st_lin); RAW[src][t] = dict(K={li: kv[li][0] for li in FULL}, V={li: kv[li][1] for li in FULL}); SECS[src].add(kv, t)
    SMK = {}
    t1 = time.time(); cache, lay, st = stream90(S, seed, VCc, nsched, nsec, hook=hook); tim['stream'] = round(time.time() - t1, 1)
    del cache, VCc; torch.cuda.empty_cache()
    c95 = fwd(S, 0, P, None)          # ovo-95's masked-read prefix: the stream's first P tokens (ends before the last prompt token)
    pq = torch.tensor(proc.tokenizer.encode(pre_q, add_special_tokens=False), device=DEV)
    c0 = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values; QMP = len(pq) - 1   # ovo-85 prefix (full prompt text)
    SMK['prefix_lengths'] = [int(P), int(len(pq))]; SMK['stream_prefix_is_ovo85_prefix_minus_last'] = bool(torch.equal(pq[:P], S['ids'][:P]))
    mem = [g['tiles'] for g in SECS['own'].G]; assert mem == [g['tiles'] for g in SECS['oth'].G]
    rows = []; t1 = time.time(); qs = qof(v)[:args.smoke] if args.smoke else qof(v)
    with torch.no_grad():
        for i in qs:
            x = QALL[i]; sid = suffix(x, post_q); qi = q83.index(i); s0, s1 = [int(w) for w in own[qi]]
            evt = [t for t, (a, b) in enumerate(T) if a < s1 and b > s0]
            if not evt: print('NO_EVIDENCE_TILE', i, flush=True); continue
            ev = (min(x['ev_a'], x['ev_b']), max(x['ev_a'], x['ev_b'])); evt_raw = {t for t, (a, b) in enumerate(T) if a < ev[1] + 1e-6 and b > ev[0]}
            g85 = [g for g, mm in enumerate(mem) if set(evt) & set(mm)]; graw = [g for g, mm in enumerate(mem) if evt_raw & set(mm)]
            LG = {'qonly_prefixpos': read_in(c0, QMP, [], sid), 'qonly_streampos': qp(c0, mp, sid)}
            for src in SOFT:
                embs = [seg_emb(src, t) for t in evt]
                LG[f'L1_{src}'] = read_in(c0, QMP, embs, sid)
                kv, ls, Lseg = seg_pass(c0, QMP, embs); E2 = {li: kv[li] for li in FULL}; mq = QMP + Lseg
                if src == 'own': LG['L1s_own'] = qp(c0, mq, sid, E2, ls)
                LG[f'L2_{src}'] = qp(c0, mq, sid, E2, None)
                LG[f'L2b_{src}'] = qp(c0, mq, sid, None, ls)
                E3, _ = catkv([RAW[src][t] for t in evt]); LG[f'L3_{src}'] = qp(c0, mp, sid, E3)
                d = torch.cat([torch.full((GWS,), float(QMP + 1 + GWS * k_ - TP[t])) for k_, t in enumerate(evt)]).to(DEV)[None].expand(3, -1)
                E3p = {li: (rot_keys(E3[li][0], d), E3[li][1]) for li in FULL}; LG[f'L3p_{src}'] = qp(c0, mq, sid, E3p)
                E4, _ = catkv([SECS[src].G[g] for g in g85]); LG[f'L4_{src}'] = qp(c0, mp, sid, E4)
                E4r, _ = catkv([SECS[src].G[g] for g in graw]) if graw else (None, None); LG[f'L4r_{src}'] = qp(c0, mp, sid, E4r) if graw else LG['qonly_streampos']
            if args.smoke and i == qs[0]:
                SMK['L1_vs_L1s_maxabs'] = float((LG['L1_own'] - LG['L1s_own']).abs().max())
                SMK['qonly_prefixpos_read_in_vs_qpass_maxabs'] = float((LG['qonly_prefixpos'] - qp(c0, QMP, sid)).abs().max())
            LG['ovo95path_qonly'] = qp(c95, mp, sid); E4r, _ = catkv([SECS['own'].G[g] for g in graw]) if graw else (None, None)
            LG['ovo95path_L4r_own'] = qp(c95, mp, sid, E4r) if graw else LG['ovo95path_qonly']
            rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], nC=nC, evt=evt, evt_raw=sorted(evt_raw), g85=g85, graw=graw,
                             lg={k: [round(float(a), 4) for a in l] for k, l in LG.items()}))
    tim['reads'] = round(time.time() - t1, 1)
    info = dict(budget=st, ntiles=len(T), G=len(mem), merges=SECS['own'].n_merge, other_video=u, P=P, mp=mp)
    vrow = dict(kind='video', video=v, nC=nC, sec=tim, info=info, smoke_checks=SMK, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in rows[0]['lg']}
    print(v, 'chunks', nC, 'q', len(qs), 'times', tim, 'total', round(time.time() - t0, 1), 'GB', vrow['gb_peak'], 'right', right, 'smoke', SMK, 'budget', st, flush=True)
    del S, c0, c95, SECS, RAW; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE', flush=True)
