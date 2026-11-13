"""ovo-92 (b): full LVBench (103 videos, 1,549 q). One carved B1 stream per video: segment section of 512 entries per layer carved out of
the detail budget (10 entries per segment = <|vision_start|> + 8 soft tokens + <|vision_end|>; nsec = 10*min(#tiles so far, 51)).
After each 30-s tile ends, the segment's tokens are run as a side forward from the current stream state (positions max+1..+10); their
K/V at the 8 full-attention layers go to a section outside the stream, then DeltaNet/conv state and caches are restored (stream unchanged;
later frames never see segments). Adjacent merge by WeMM cosine when > 51 groups, count-weighted means, log(count) bias. Three sections:
trained own (ovo-90 c100_m8 projector + its 8 per-layer biases), trained other-video (next video in sorted order, tiles cycled, same count
and timing), untrained ovo-85 abl_distill own. Merge rule (change 2026-11-07): stored-V centred cosine, see SegSec; WeMM vectors are
discarded after the segment KV is computed. Reads: none / trained own / trained other / untrained own with segment logit -3 (ovo-89).
Tiles: results/r83/v (ovo-51 videos) or results/r92/tiles. Smoke: stream with side forwards vs the same stream without them (bitwise)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r92/v'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--videos', default=''); ap.add_argument('--mergecheck', type=int, default=0); ap.add_argument('--both_rules', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
import memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); CAPSEG, GWS = 512, 10
VALL = sorted({x['video_rel'] for x in QALL.values()}); S51 = set(json.load(open(f'{B}/data/qsel51.json'))['videos']); SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = args.videos.split(':') if args.videos else ([min(VALL, key=lambda v: need[v])] if args.smoke else assign[args.part])
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
ck = torch.load(f'{B}/results/r90/runs/c100_m8/final.pt', map_location='cpu'); PT = Proj(float(ck['VIS_RMS']), 8).to(DEV); PT.load_state_dict({k: v.float() for k, v in ck['proj'].items()}); PT.eval()
BT = ck['bvec'].to(DEV); P0 = load_proj(f'{B}/results/r85/ckpt/abl_distill.pt', 8); P0.eval()
VL = [3, 7, 11, 15, 19]
class SegSec:
    """segment section outside the stream. Merge rule 'v' (main, 2026-11-07 change): no WeMM vector is kept; each group's descriptor =
    its V at layers 3/7/11/15/19 averaged over entries and heads (concatenated), centred by the mean descriptor of the groups currently
    in the section; the adjacent pair with the highest centred cosine is merged (count-weighted means, log(count) bias). Rule 'wemm' =
    old WeMM-cosine rule (comparison only). track=True records, at every merge, the pair the other rule would have chosen."""
    def __init__(s, cap, rule='v', track=False): s.cap = cap; s.G = []; s.n_ins = 0; s.rule = rule; s.track = track; s.agree = []
    @staticmethod
    def desc(V): return torch.cat([V[li][0].float().mean(dim=(0, 1)) for li in VL])
    def _scores(s, rule):
        if rule == 'v':
            Dm = torch.stack([g['d'] for g in s.G]); Dm = Dm - Dm.mean(0, keepdim=True); Dm = Dm / Dm.norm(dim=1, keepdim=True).clamp_min(1e-8)
            return (Dm[:-1] * Dm[1:]).sum(1).cpu().numpy()
        Wn = np.stack([g['w'] / np.linalg.norm(g['w']) for g in s.G]); return (Wn[:-1] * Wn[1:]).sum(1)
    def add(s, kv, w, t):
        V = {li: kv[li][1] for li in FULL}
        s.G.append(dict(K={li: kv[li][0] for li in FULL}, V=V, c=1, d=s.desc(V), w=(np.asarray(w, np.float64) if (s.rule == 'wemm' or s.track) else None), tiles=[t])); s.n_ins += 1
        while GWS * len(s.G) > s.cap:
            sc = s._scores(s.rule); g_ = int(np.argmax(sc))
            if s.track:
                o = s._scores('wemm' if s.rule == 'v' else 'v'); go = int(np.argmax(o)); rank = int((sc > sc[go]).sum()) + 1
                s.agree.append((g_ == go, rank, len(sc)))
            a, b = s.G[g_], s.G[g_ + 1]; c1, c2 = a['c'], b['c']
            mg = lambda X, Y: ((c1 * X.float() + c2 * Y.float()) / (c1 + c2)).to(X.dtype)
            Vn = {li: mg(a['V'][li], b['V'][li]) for li in FULL}
            s.G[g_] = dict(K={li: mg(a['K'][li], b['K'][li]) for li in FULL}, V=Vn, c=c1 + c2, d=s.desc(Vn),
                           w=((c1 * a['w'] + c2 * b['w']) / (c1 + c2) if a['w'] is not None else None), tiles=a['tiles'] + b['tiles']); del s.G[g_ + 1]
    def section(s, bvec=None, off=0.0):
        E = {li: (torch.cat([g['K'][li] for g in s.G], 2), torch.cat([g['V'][li] for g in s.G], 2)) for li in FULL}
        cnt = torch.cat([torch.full((GWS,), math.log(g['c']) + off) for g in s.G]).to(DEV)
        return E, {li: cnt + (bvec[j] if bvec is not None else 0.0) for j, li in enumerate(FULL)}
def tiles(v, nC):
    f = f'{B}/results/r83/v/{v}.npz' if v in S51 else f'{B}/results/r92/tiles/{v}.npz'
    z = np.load(f); T = [(int(a), int(b)) for a, b in z['tiles']]; W = z['tile'].astype(np.float32)
    keep = [t for t, (a, b) in enumerate(T) if b <= nC]; return [T[t] for t in keep], W[keep]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    T, Wo = tiles(v, nC); u = VALL[(VALL.index(v) + 1) % len(VALL)]
    if args.smoke and u not in S51 and not os.path.exists(f'{B}/results/r92/tiles/{u}.npz'): u = sorted(S51 - {v})[0]   # smoke only: tiles of the next video may not exist yet
    _, Wu = tiles(u, need[u]); Wx = Wu[np.arange(len(T)) % len(Wu)]
    kends = [b - 1 for a, b in T]; nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; seed = int(SIDX[v])
    nsec = nsec_schedule(kends, nC, GWS, CAPSEG - CAPSEG % GWS)
    with torch.no_grad():
        SOFT = {'trained_own': PT(torch.from_numpy(Wo).to(DEV)), 'trained_other': PT(torch.from_numpy(Wx).to(DEV)), 'untrained_own': P0(torch.from_numpy(Wo).to(DEV))}
    WS = {'trained_own': Wo, 'trained_other': Wx, 'untrained_own': Wo}
    SECS = {k: SegSec(CAPSEG, 'v', track=bool(args.mergecheck)) for k in SOFT}
    if args.both_rules: SECS.update({k + '_wemmmerge': SegSec(CAPSEG, 'wemm') for k in ('trained_own', 'trained_other')}); SOFT.update({k + '_wemmmerge': SOFT[k] for k in ('trained_own', 'trained_other')}); WS.update({k + '_wemmmerge': WS[k] for k in ('trained_own', 'trained_other')})
    SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    EV = EMB(torch.tensor([VSTART, VEND], device=DEV))
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            for key_, sec in SECS.items():
                e = torch.cat([EV[:1], SOFT[key_][t], EV[1:]])[None]
                lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
                kv = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                for li in FULL:
                    assert cache.layers[li].keys.shape[2] == N0[li] + GWS
                    cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                set_lin(cache, st_lin); sec.add(kv, WS[key_][t], t)
    SMK = {}
    if args.smoke and not args.mergecheck:
        t1 = time.time(); cR, layR, _ = stream90(S, seed, VCc, nsched, nsec); tim['ref_stream'] = round(time.time() - t1, 1)
        KR = {li: (cR.layers[li].keys.clone(), cR.layers[li].values.clone()) for li in FULL}; LR = lin_states(cR); del cR; torch.cuda.empty_cache()
    t1 = time.time(); cache, lay, st = stream90(S, seed, VCc, nsched, nsec, hook=hook); tim['stream'] = round(time.time() - t1, 1)
    if args.smoke and not args.mergecheck:
        SMK['stream_kv_bitwise_with_vs_without_side'] = all(torch.equal(cache.layers[li].keys, KR[li][0]) and torch.equal(cache.layers[li].values, KR[li][1]) for li in FULL)
        L2 = lin_states(cache); SMK['deltanet_bitwise'] = all(torch.equal(L2[i][0], LR[i][0]) and torch.equal(L2[i][1], LR[i][1]) for i in LR); del KR, LR
    RD = {'trained_own': SECS['trained_own'].section(BT), 'trained_other': SECS['trained_other'].section(BT), 'untrained_own_off3': SECS['untrained_own'].section(None, -3.0)}
    if args.both_rules: RD.update({k + '_wemmmerge': SECS[k + '_wemmmerge'].section(BT) for k in ('trained_own', 'trained_other')})
    del SOFT, WS, Wo, Wx    # WeMM vectors not kept past the segment KV (merge rule 'v' never uses them)
    rows = []; t1 = time.time(); qs = qof(v)[:args.smoke] if args.smoke else qof(v)
    with torch.no_grad():
        for i in qs:
            x = QALL[i]; sid = suffix(x, post_q); lg = {'none': qpass(cache, mp, sid, lens=False, scorer=lscore)[0]}
            for k, (E, BZ) in RD.items(): lg[k] = qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]
            if args.smoke: SMK.setdefault('none_repeat_equal', []).append(bool(torch.equal(qpass(cache, mp, sid, lens=False, scorer=lscore)[0], lg['none'])))
            rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], nC=nC, lg={k: [round(float(a), 4) for a in l] for k, l in lg.items()}))
    tim['reads'] = round(time.time() - t1, 1)
    info = dict(budget=st, ntiles=len(T), groups={k: len(s.G) for k, s in SECS.items()}, seg_entries_end=nsec[-1], other_video=u, lay=lay,
                merges={k: s.n_ins - len(s.G) for k, s in SECS.items()},
                merge_agree={k: dict(n=len(s.agree), same=float(np.mean([a[0] for a in s.agree])) if s.agree else None, rank_mean=float(np.mean([a[1] for a in s.agree])) if s.agree else None,
                                     rank_median=float(np.median([a[1] for a in s.agree])) if s.agree else None, npairs_mean=float(np.mean([a[2] for a in s.agree])) if s.agree else None) for k, s in SECS.items() if s.track})
    vrow = dict(kind='video', video=v, nC=nC, P=P, sec=tim, info=info, smoke_checks=SMK, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in rows[0]['lg']}
    print(v, 'chunks', nC, 'q', len(qs), 'times', tim, 'total', round(time.time() - t0, 1), 'GB', vrow['gb_peak'], 'right', right, 'smoke', SMK, 'info', {k: info[k] for k in ('ntiles', 'groups', 'seg_entries_end', 'merges', 'merge_agree')}, 'budget', st, flush=True)
    del S, VCc, cache, RD, SECS; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
for v in vids:
    if os.path.exists(f'{OD}/{v}.jsonl'): continue
    try: one(v)
    except torch.cuda.OutOfMemoryError as e:      # OOM on a small GPU: skip this video, leave it for a larger node
        print('OOM_SKIP', v, need[v], torch.cuda.get_device_name(0), flush=True); torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
