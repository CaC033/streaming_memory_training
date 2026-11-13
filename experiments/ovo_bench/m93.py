"""ovo-93: merge-rule comparison on LVBench 314 (ovo-51's 20 videos). One carved B1 stream per video (segment section 512 entries per layer
carved out of the detail budget; 10 entries per segment = <|vision_start|> + 8 soft tokens + <|vision_end|>; nsec = 10*min(#tiles, 51)).
Segment KV: ovo-90 trained m=8 projector on the ovo-83 30-s tile WeMM vector, side forward from the current stream state after the tile's
last chunk (positions max+1..+10), K/V of the 8 full-attention layers kept outside the stream; DeltaNet/conv state and caches restored.
The same segment KV feeds several independent sections that differ only in what happens when the section is full (> 51 groups):
  r1 adjacent pair with the smallest combined count (ties -> older pair) -> count-weighted mean of K/V per entry slot; read with log(count) bias (+ ovo-90 per-layer biases)
  r2 same merge as r1; read without the log(count) bias
  r3 same pair choice as r1 -> keep the newer segment's real K/V, drop the older; count kept, no count bias
  r4 drop the oldest segment (no merging; the most recent 51 segments)
  r5 no merging and no cap (all segments; the detail store is carved the same as the others; extra bytes reported)
  r6 adjacent pair with the highest centred cosine of stored V (layers 3/7/11/15/19, mean over entries and heads, centred by the mean over
     the groups currently in the section) -> count-weighted mean, no count bias
  r7 same pair choice as r6 -> keep the newer member's real K/V, no bias
  r1w r1 with the old pair choice: adjacent pair with the highest WeMM cosine (ovo-91 reproduction; the only section that keeps WeMM vectors)
All reads add the ovo-90 learned per-layer segment biases. Reads: none / r1 / r2 / r3 / r4 / r5 / r6 / r7 / r1w. WeMM vectors are dropped after the
segment KV is computed (except r1w's merge key)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r93/v'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
import memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); CAPSEG, GWS = 512, 10; GMAX = CAPSEG // GWS
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
ck = torch.load(f'{B}/results/r90/runs/c100_m8/final.pt', map_location='cpu'); PT = Proj(float(ck['VIS_RMS']), 8).to(DEV); PT.load_state_dict({k: v.float() for k, v in ck['proj'].items()}); PT.eval()
BT = ck['bvec'].to(DEV)
VL = [3, 7, 11, 15, 19]
def desc(V): return torch.cat([V[li][0].float().mean(dim=(0, 1)) for li in VL])
class Sec:
    def __init__(s, rule): s.rule = rule; s.G = []; s.n_ins = 0; s.n_merge = 0; s.n_drop = 0; s.max_groups = 0; s.same_as_min = []
    def add(s, kv, w, t):
        s.G.append(dict(K={li: kv[li][0] for li in FULL}, V={li: kv[li][1] for li in FULL}, c=1, w=(np.asarray(w, np.float64) if s.rule == 'avg_wemm' else None), tiles=[t])); s.n_ins += 1
        while s.rule != 'nocap' and len(s.G) > GMAX:
            if s.rule == 'drop_oldest': del s.G[0]; s.n_drop += 1; continue
            cs = [s.G[i]['c'] + s.G[i + 1]['c'] for i in range(len(s.G) - 1)]; gmin = int(np.argmin(cs))
            if s.rule == 'avg_wemm':
                Wn = np.stack([g['w'] / np.linalg.norm(g['w']) for g in s.G]); g_ = int(np.argmax((Wn[:-1] * Wn[1:]).sum(1)))
            elif s.rule in ('vsim_avg', 'vsim_keep'):   # highest centred cosine of stored V (layers 3/7/11/15/19, mean over entries and heads)
                Dm = torch.stack([desc(g['V']) for g in s.G]); Dm = Dm - Dm.mean(0, keepdim=True); Dm = Dm / Dm.norm(dim=1, keepdim=True).clamp_min(1e-8)
                g_ = int(torch.argmax((Dm[:-1] * Dm[1:]).sum(1))); s.same_as_min.append(g_ == gmin)
            else: g_ = gmin       # adjacent pair with the smallest combined count (ties -> older pair): history coarsens evenly, like a binary counter
            a, b = s.G[g_], s.G[g_ + 1]; c1, c2 = a['c'], b['c']
            if s.rule in ('keep_newer', 'vsim_keep'): s.G[g_] = dict(K=b['K'], V=b['V'], c=c1 + c2, w=None, tiles=a['tiles'] + b['tiles'])
            else:
                mg = lambda X, Y: ((c1 * X.float() + c2 * Y.float()) / (c1 + c2)).to(X.dtype)
                s.G[g_] = dict(K={li: mg(a['K'][li], b['K'][li]) for li in FULL}, V={li: mg(a['V'][li], b['V'][li]) for li in FULL}, c=c1 + c2,
                               w=((c1 * a['w'] + c2 * b['w']) / (c1 + c2) if a['w'] is not None else None), tiles=a['tiles'] + b['tiles'])
            del s.G[g_ + 1]; s.n_merge += 1
        s.max_groups = max(s.max_groups, len(s.G))
    def section(s, count_bias):
        E = {li: (torch.cat([g['K'][li] for g in s.G], 2), torch.cat([g['V'][li] for g in s.G], 2)) for li in FULL}
        cnt = torch.cat([torch.full((GWS,), math.log(g['c']) if count_bias else 0.0) for g in s.G]).to(DEV)
        return E, {li: cnt + BT[j] for j, li in enumerate(FULL)}
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    z = np.load(f'{B}/results/r83/v/{v}.npz'); T = [(int(a), int(b)) for a, b in z['tiles']]; Wt = z['tile'].astype(np.float32)
    keep = [t for t, (a, b) in enumerate(T) if b <= nC]; T = [T[t] for t in keep]; Wt = Wt[keep]
    kends = [b - 1 for a, b in T]; nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; seed = int(SIDX[v]); nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    with torch.no_grad(): SOFT = PT(torch.from_numpy(Wt).to(DEV))
    SECS = {'r1': Sec('avg_old'), 'r3': Sec('keep_newer'), 'r4': Sec('drop_oldest'), 'r5': Sec('nocap'), 'r1w': Sec('avg_wemm'), 'r6': Sec('vsim_avg'), 'r7': Sec('vsim_keep')}   # r2 = r1's section read without count bias
    SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    EV = EMB(torch.tensor([VSTART, VEND], device=DEV)); CNT = {'over': 0}
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            e = torch.cat([EV[:1], SOFT[t], EV[1:]])[None]
            lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
            kv = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
            for li in FULL:
                assert cache.layers[li].keys.shape[2] == N0[li] + GWS
                cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
            set_lin(cache, st_lin)
            for nm, sec in SECS.items():
                sec.add(kv, Wt[t], t)
                if nm != 'r5' and GWS * len(sec.G) > nsec[k]: CNT['over'] += 1     # section entries must stay within the carved amount
    SMK = {}
    if args.smoke:
        cR, _, _ = stream90(S, seed, VCc, nsched, nsec); KR = {li: (cR.layers[li].keys.clone(), cR.layers[li].values.clone()) for li in FULL}; LR = lin_states(cR); del cR; torch.cuda.empty_cache()
    t1 = time.time(); cache, lay, st = stream90(S, seed, VCc, nsched, nsec, hook=hook); tim['stream'] = round(time.time() - t1, 1)
    del Wt          # WeMM vectors no longer needed (r1w keeps its own merged copies inside its groups)
    if args.smoke:
        SMK['stream_kv_bitwise_with_vs_without_side'] = all(torch.equal(cache.layers[li].keys, KR[li][0]) and torch.equal(cache.layers[li].values, KR[li][1]) for li in FULL)
        L2 = lin_states(cache); SMK['deltanet_bitwise'] = all(torch.equal(L2[i][0], LR[i][0]) and torch.equal(L2[i][1], LR[i][1]) for i in LR); del KR, LR
    SMK['entries_over_carve_events'] = CNT['over']
    RD = {'r1': SECS['r1'].section(True), 'r2': SECS['r1'].section(False), 'r3': SECS['r3'].section(False), 'r4': SECS['r4'].section(False),
          'r5': SECS['r5'].section(False), 'r1w': SECS['r1w'].section(True), 'r6': SECS['r6'].section(False), 'r7': SECS['r7'].section(False)}
    rows = []; t1 = time.time(); qs = qof(v)[:args.smoke] if args.smoke else qof(v)
    with torch.no_grad():
        for i in qs:
            x = QALL[i]; sid = suffix(x, post_q); lg = {'none': qpass(cache, mp, sid, lens=False, scorer=lscore)[0]}
            for k, (E, BZ) in RD.items(): lg[k] = qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]
            rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], nC=nC, lg={k: [round(float(a), 4) for a in l] for k, l in lg.items()}))
    tim['reads'] = round(time.time() - t1, 1)
    info = dict(budget=st, ntiles=len(T), carve_entries_end=nsec[-1], P=P, base_entries_end=None,
                sec={nm: dict(groups_end=len(s.G), entries_end=GWS * len(s.G), max_groups=s.max_groups, merges=s.n_merge, drops=s.n_drop, n_ins=s.n_ins, same_as_min=int(sum(s.same_as_min)), n_vsim=len(s.same_as_min)) for nm, s in SECS.items()},
                stream_entries_end=sum(P + d['old'] + d['rec'] for d in lay))
    vrow = dict(kind='video', video=v, nC=nC, sec=tim, info=info, smoke_checks=SMK, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in rows[0]['lg']}
    print(v, 'chunks', nC, 'q', len(qs), 'times', tim, 'total', round(time.time() - t0, 1), 'GB', vrow['gb_peak'], 'right', right, 'smoke', SMK, 'sec', info['sec'], 'budget', st, flush=True)
    del S, VCc, cache, RD, SECS; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE', flush=True)
