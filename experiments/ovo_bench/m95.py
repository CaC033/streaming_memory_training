"""ovo-95: three diagnostic tests on LVBench 314 (ovo-51's 20 videos), one job. Setting = ovo-91 best cell with ovo-93 rule 2: carved B1
stream (segment section 512 entries per layer carved out of the detail budget; 10 entries per segment = <|vision_start|> + 8 soft tokens +
<|vision_end|>; nsec = 10*min(#tiles, 51)); segment KV by side forward from the current stream state after each 30-s tile (positions
max+1..+10), stream restored (unchanged); when full, merge the adjacent pair with the smallest combined count (ties -> older), count-weighted
mean of K/V, no count bias. Sections on the same stream: T = ovo-90 trained m=8 projector (+ its 8 per-layer biases), U = untrained ovo-85
abl_distill (no bias), TX / UX = the same projectors on the next qsel51 video's tiles (cycled), side-forwarded from THIS stream's state
(same count and timing, hence the same group slots), Tpos = T with every segment's K stored re-rotated to a reference position and read
re-rotated to the latest segment's position (p_last + j).
Test 1 (forced routing, oracle evidence): read all groups, +b (b = 0..4) on the attention logits of the groups overlapping the evidence
interval; controls at the same b: TX at the same slots; 5 fixed draws of the same number of non-evidence T groups. U / UX also.
At b = 0 the attention of ALL question tokens (mean over heads) to every group is recorded for T, TX, U, Tpos.
Test 2: Tpos at b = 0 and b = 2.
Test 3 (translation): detail store and recent window masked; the question reads the prefix (prompt KV and the DeltaNet/conv state after
the prefix only) plus the evidence-overlap groups of T / U, or TX / UX at the same slots, or nothing (question only)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r95/v'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
import m90lib, memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); CAPSEG, GWS = 512, 10; GMAX = CAPSEG // GWS; BS = [0, 1, 2, 3, 4]; NRAND = 5
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
ck = torch.load(f'{B}/results/r90/runs/c100_m8/final.pt', map_location='cpu'); PT = Proj(float(ck['VIS_RMS']), 8).to(DEV); PT.load_state_dict({k: v.float() for k, v in ck['proj'].items()}); PT.eval()
BT = ck['bvec'].to(DEV); P0 = load_proj(f'{B}/results/r85/ckpt/abl_distill.pt', 8); P0.eval()
# ---- attention of all question tokens to the appended section (mean over heads), per full-attention layer
CAPT = {'on': False, 'out': {}}
_a90 = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn95(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if CAPT['on'] and m90lib.TRN['on'] and li in FULL and li in m90lib.TRN['bias']:
        nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk, d = query.shape[1], key.shape[1], query.shape[-1]; rep = Hq // Hk
        sc_ = kw.get('scaling', getattr(module, 'scaling', None)); bz = m90lib.TRN['bias'][li].float(); nb = bz.shape[0]
        s = torch.matmul(query[0].float().view(Hk, rep, nq, d), key[0].float()[:, None].transpose(-1, -2)) * sc_
        i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
        s = s.masked_fill((j > nc + i)[None, None], float('-inf')); s[..., nc - nb:nc] += bz
        p = torch.softmax(s, -1).reshape(Hq, nq, nk).mean(0); del s
        CAPT['out'][li] = p[:, nc - nb:nc].reshape(nq, -1, GWS).sum(-1).cpu().numpy(); del p
    return _a90(module, query, key, value, attention_mask, **kw)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn95
class Sec:
    """segment section; merge = adjacent pair with the smallest combined count (ties -> older), count-weighted mean. rot_ref: K stored
    re-rotated to positions rot_ref + j (position control)."""
    def __init__(s, rot_ref=None): s.G = []; s.n_ins = 0; s.n_merge = 0; s.rot_ref = rot_ref
    def add(s, kv, t, pos0):
        K = {li: kv[li][0] for li in FULL}
        if s.rot_ref is not None:
            d = torch.full((3, GWS), float(s.rot_ref - pos0), device=DEV); K = {li: rot_keys(K[li], d) for li in FULL}
        s.G.append(dict(K=K, V={li: kv[li][1] for li in FULL}, c=1, tiles=[t])); s.n_ins += 1
        while len(s.G) > GMAX:
            cs = [s.G[i]['c'] + s.G[i + 1]['c'] for i in range(len(s.G) - 1)]; g_ = int(np.argmin(cs))
            a, b = s.G[g_], s.G[g_ + 1]; c1, c2 = a['c'], b['c']
            mg = lambda X, Y: ((c1 * X.float() + c2 * Y.float()) / (c1 + c2)).to(X.dtype)
            s.G[g_] = dict(K={li: mg(a['K'][li], b['K'][li]) for li in FULL}, V={li: mg(a['V'][li], b['V'][li]) for li in FULL}, c=c1 + c2, tiles=a['tiles'] + b['tiles']); del s.G[g_ + 1]; s.n_merge += 1
    def section(s, bvec=None, sel=None, boost=(), b=0.0, rot_to=None):
        idx = list(range(len(s.G))) if sel is None else list(sel)
        Ks = {li: torch.cat([s.G[g]['K'][li] for g in idx], 2) for li in FULL}
        if rot_to is not None:
            d = torch.full((3, GWS * len(idx)), float(rot_to - s.rot_ref), device=DEV); Ks = {li: rot_keys(Ks[li], d) for li in FULL}
        E = {li: (Ks[li], torch.cat([s.G[g]['V'][li] for g in idx], 2)) for li in FULL}
        bst = set(boost); col = torch.cat([torch.full((GWS,), float(b) if g in bst else 0.0) for g in idx]).to(DEV)
        return E, {li: col + (bvec[j] if bvec is not None else 0.0) for j, li in enumerate(FULL)}
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    z = np.load(f'{B}/results/r83/v/{v}.npz'); T = [(int(a), int(b)) for a, b in z['tiles']]; Wo = z['tile'].astype(np.float32)
    keep = [t for t, (a, b) in enumerate(T) if b <= nC]; T = [T[t] for t in keep]; Wo = Wo[keep]
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; zu = np.load(f'{B}/results/r83/v/{u}.npz'); Wx = zu['tile'].astype(np.float32)[np.arange(len(T)) % len(zu['tile'])]
    kends = [b - 1 for a, b in T]; nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; seed = int(SIDX[v]); nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    tpos = [maxpos(S, ke) + 1 for ke in kends]; p_last = tpos[-1]
    with torch.no_grad():
        SOFT = {'T': PT(torch.from_numpy(Wo).to(DEV)), 'TX': PT(torch.from_numpy(Wx).to(DEV)), 'U': P0(torch.from_numpy(Wo).to(DEV)), 'UX': P0(torch.from_numpy(Wx).to(DEV))}
    del Wo, Wx       # WeMM vectors not kept
    SECS = {k: Sec() for k in SOFT}; SECS['Tpos'] = Sec(rot_ref=0)
    SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    EV = EMB(torch.tensor([VSTART, VEND], device=DEV))
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            for src in SOFT:
                e = torch.cat([EV[:1], SOFT[src][t], EV[1:]])[None]
                lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
                kv = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                for li in FULL:
                    assert cache.layers[li].keys.shape[2] == N0[li] + GWS
                    cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                set_lin(cache, st_lin); SECS[src].add(kv, t, mpn + 1)
                if src == 'T': SECS['Tpos'].add(kv, t, mpn + 1)
    SMK = {}
    if args.smoke:
        cR, _, _ = stream90(S, seed, VCc, nsched, nsec); KR = {li: (cR.layers[li].keys.clone(), cR.layers[li].values.clone()) for li in FULL}; LR = lin_states(cR); del cR; torch.cuda.empty_cache()
    t1 = time.time(); cache, lay, st = stream90(S, seed, VCc, nsched, nsec, hook=hook); tim['stream'] = round(time.time() - t1, 1)
    if args.smoke:
        SMK['stream_kv_bitwise_with_vs_without_side'] = all(torch.equal(cache.layers[li].keys, KR[li][0]) and torch.equal(cache.layers[li].values, KR[li][1]) for li in FULL)
        L2 = lin_states(cache); SMK['deltanet_bitwise'] = all(torch.equal(L2[i][0], LR[i][0]) and torch.equal(L2[i][1], LR[i][1]) for i in LR); del KR, LR
    mem = [g['tiles'] for g in SECS['T'].G]; assert all([g['tiles'] for g in s.G] == mem for s in SECS.values()), 'group slots differ between sections'
    G = len(mem); c0 = fwd(S, 0, P, None)       # prefix-only cache (prompt KV + DeltaNet/conv state after the prefix)
    BV = {'T': BT, 'TX': BT, 'U': None, 'UX': None, 'Tpos': BT}
    rows = []; t1 = time.time(); qs = qof(v)[:args.smoke] if args.smoke else qof(v)
    with torch.no_grad():
        for i in qs:
            x = QALL[i]; sid = suffix(x, post_q); ev = (min(x['ev_a'], x['ev_b']), max(x['ev_a'], x['ev_b']))
            evt = {t for t, (a, b) in enumerate(T) if a < ev[1] + 1e-6 and b > ev[0]}; evg = [g for g, mm in enumerate(mem) if evt & set(mm)]
            non = [g for g in range(G) if g not in evg]; rng = np.random.default_rng(int(i) * 7 + 95)
            rands = [sorted(rng.choice(non, min(len(evg), len(non)), replace=False).tolist()) for _ in range(NRAND)]
            LG, AT = {}, {}
            def rd(name, cch, sec=None, bv=None, cap=False, **kw):
                if sec is None or (kw.get('sel') is not None and len(kw['sel']) == 0): lg = qpass(cch, mp, sid, lens=False, scorer=lscore)[0]
                else:
                    E, BZ = SECS[sec].section(bv, **kw); CAPT.update(on=cap, out={}); lg = qpass(cch, mp, sid, E, BZ, lens=False, scorer=lscore)[0]; CAPT['on'] = False
                    if cap:
                        A = np.stack([CAPT['out'][li] for li in FULL])      # (8 layers, nq, G)
                        AT[name] = dict(gdist=np.round(A.mean(1), 6).tolist(), last=np.round(A[:, -1], 6).tolist(), tok_seg=np.round(A.sum(2), 5).tolist(),
                                        tok_ev=np.round(A[:, :, evg].sum(2), 6).tolist() if evg else None)
                LG[name] = [round(float(a), 4) for a in lg]
            rd('none', cache)
            for b in BS:
                for sec in ('T', 'TX', 'U', 'UX'): rd(f'{sec}_all_b{b}', cache, sec, BV[sec], cap=(b == 0 and sec in ('T', 'TX', 'U')), boost=evg, b=b)
                for r_, rs in enumerate(rands): rd(f'T_rand{r_}_b{b}', cache, 'T', BT, boost=rs, b=b)
            for b in (0, 2): rd(f'Tpos_all_b{b}', cache, 'Tpos', BT, cap=(b == 0), boost=evg, b=b, rot_to=p_last)
            rd('mask_qonly', c0)
            for sec in ('T', 'U', 'TX', 'UX'): rd(f'mask_{sec}_ev', c0, sec, BV[sec], sel=evg)
            if args.smoke and i == qs[0]:
                E, BZ = SECS['T'].section(BT); SMK['b0_equals_plain_all'] = bool(torch.equal(qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0].float().cpu().round(decimals=4), torch.tensor(LG['T_all_b0'])))
            rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], nC=nC, ev=list(ev), evg=evg, G=G, rands=rands, lg=LG, att=AT))
    tim['reads'] = round(time.time() - t1, 1)
    info = dict(budget=st, ntiles=len(T), G=G, merges=SECS['T'].n_merge, p_last=p_last, tpos=tpos, other_video=u, lay=lay)
    vrow = dict(kind='video', video=v, nC=nC, sec=tim, info=info, smoke_checks=SMK, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in ('none', 'T_all_b0', 'T_all_b2', 'TX_all_b2', 'Tpos_all_b0', 'mask_qonly', 'mask_T_ev', 'mask_TX_ev')}
    print(v, 'chunks', nC, 'q', len(qs), 'times', tim, 'total', round(time.time() - t0, 1), 'GB', vrow['gb_peak'], 'right', right, 'smoke', SMK, 'G', G, 'budget', st, flush=True)
    del S, VCc, cache, c0, SECS; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE', flush=True)
