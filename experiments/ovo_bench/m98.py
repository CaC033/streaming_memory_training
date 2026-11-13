"""ovo-98: does the ovo-97 KV-only-trained projector's gain survive the real system? LVBench 314 (ovo-51's 20 videos), one job.
Stream = ovo-95 framework: carved B1 stream (segment section 512 entries per layer carved out of the detail budget; 10 entries per segment =
<|vision_start|> + 8 soft tokens + <|vision_end|>); segment KV by side forward from the stream state at the end of each 30-s tile (positions
max+1..+10), stream restored (bitwise unchanged); when full, merge the adjacent pair with the smallest summed count, count-weighted mean, no bias.
Sections on the same stream: N = ovo-97 projector (trained for the KV-only read) own video, NX = N on the next qsel51 video's tiles (cycled,
same group slots), O = ovo-85 abl_distill own, OX = O other. No learned biases.
Full-system reads (detail store + recent window present, stream prompt prefix, question at the stream end): none; all groups of N/NX/O/OX;
+b (2, 3) on the attention logits of the groups overlapping the raw evidence span (ovo-95 definition) for N, NX (same slots), O, and for N
on 5 fixed draws of the same number of non-evidence groups.
Masked diagnostics (detail store + window masked; ovo-85 full prompt prefix as ovo-96/97; evidence = ovo-83 'own'-span tiles), per projector
and source: L2 = segment KV computed right after the prefix (DeltaNet reset; = ovo-97 KV-only read), L3 = stream-time side-forward KV of the
evidence tiles unmerged, original positions, question at the stream end; L4 = merged groups containing an evidence tile; L4r = merged groups
overlapping the raw evidence span; q-only at both question positions."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r98/v'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
import m90lib, memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); CAPSEG, GWS = 512, 10; GMAX = CAPSEG // GWS; BSB = [2, 3]; NRAND = 5
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
PJ = {'N': load_proj(f'{B}/results/r97/ckpt/kvonly_distill.pt', 8), 'O': load_proj(f'{B}/results/r85/ckpt/abl_distill.pt', 8)}
for p_ in PJ.values(): p_.eval()
class Sec:
    def __init__(s): s.G = []; s.n_merge = 0
    def add(s, kv, t):
        s.G.append(dict(K={li: kv[li][0] for li in FULL}, V={li: kv[li][1] for li in FULL}, c=1, tiles=[t]))
        while len(s.G) > GMAX:
            cs = [s.G[i]['c'] + s.G[i + 1]['c'] for i in range(len(s.G) - 1)]; g_ = int(np.argmin(cs)); a, b = s.G[g_], s.G[g_ + 1]; c1, c2 = a['c'], b['c']
            mg = lambda X, Y: ((c1 * X.float() + c2 * Y.float()) / (c1 + c2)).to(X.dtype)
            s.G[g_] = dict(K={li: mg(a['K'][li], b['K'][li]) for li in FULL}, V={li: mg(a['V'][li], b['V'][li]) for li in FULL}, c=c1 + c2, tiles=a['tiles'] + b['tiles']); del s.G[g_ + 1]; s.n_merge += 1
    def section(s, sel=None, boost=(), b=0.0):
        idx = list(range(len(s.G))) if sel is None else list(sel)
        E = {li: (torch.cat([s.G[g]['K'][li] for g in idx], 2), torch.cat([s.G[g]['V'][li] for g in idx], 2)) for li in FULL}
        bst = set(boost); col = torch.cat([torch.full((GWS,), float(b) if g in bst else 0.0) for g in idx]).to(DEV)
        return E, {li: col for li in FULL}
def catkv(items): return {li: (torch.cat([x['K'][li] for x in items], 2), torch.cat([x['V'][li] for x in items], 2)) for li in FULL}
@torch.no_grad()
def seg_pass(cache, pos0, embs):
    st = lin_states(cache); orig = kv_of(cache); N0 = {li: orig[li][0].shape[2] for li in FULL}; BST.update(on=True, calls=0)
    try:
        e = torch.cat(embs)[None]; L = e.shape[1]; p = (pos0 + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        return {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}, L
    finally:
        BST['on'] = False; set_kv(cache, orig); set_lin(cache, st)
def qp(cache, mp, sid, E=None, BZ=None):
    if E is not None and BZ is None: BZ = {li: torch.zeros(E[li][0].shape[2], device=DEV) for li in FULL}
    return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]
pq = torch.tensor(proc.tokenizer.encode(pre_q, add_special_tokens=False), device=DEV); QMP = len(pq) - 1
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    z = np.load(f'{B}/results/r83/v/{v}.npz'); T = [(int(a), int(b)) for a, b in z['tiles']]; keep = [t for t, (a, b) in enumerate(T) if b <= nC]; T = [T[t] for t in keep]
    Wo = z['tile'].astype(np.float32)[keep]; q83 = [int(u) for u in z['qids']]; own = z['own']
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; zu = np.load(f'{B}/results/r83/v/{u}.npz'); Wx = zu['tile'].astype(np.float32)[np.arange(len(T)) % len(zu['tile'])]
    kends = [b - 1 for a, b in T]; nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; seed = int(SIDX[v]); nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    with torch.no_grad():
        SOFT = {'N': PJ['N'](torch.from_numpy(Wo).to(DEV)), 'NX': PJ['N'](torch.from_numpy(Wx).to(DEV)), 'O': PJ['O'](torch.from_numpy(Wo).to(DEV)), 'OX': PJ['O'](torch.from_numpy(Wx).to(DEV))}
    del Wo, Wx
    SECS = {k: Sec() for k in SOFT}; RAW = {k: [None] * len(T) for k in SOFT}; SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    EV = EMB(torch.tensor([VSTART, VEND], device=DEV)); seg_emb = lambda src, t: torch.cat([EV[:1], SOFT[src][t], EV[1:]])
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            for src in SOFT:
                lm(inputs_embeds=seg_emb(src, t)[None], position_ids=p, past_key_values=cache, use_cache=True)
                kv = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                for li in FULL:
                    assert cache.layers[li].keys.shape[2] == N0[li] + GWS
                    cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                set_lin(cache, st_lin); RAW[src][t] = dict(K={li: kv[li][0] for li in FULL}, V={li: kv[li][1] for li in FULL}); SECS[src].add(kv, t)
    SMK = {}
    if args.smoke:
        cR, _, _ = stream90(S, seed, VCc, nsched, nsec); KR = {li: (cR.layers[li].keys.clone(), cR.layers[li].values.clone()) for li in FULL}; LR = lin_states(cR); del cR; torch.cuda.empty_cache()
    t1 = time.time(); cache, lay, st = stream90(S, seed, VCc, nsched, nsec, hook=hook); tim['stream'] = round(time.time() - t1, 1)
    if args.smoke:
        SMK['stream_kv_bitwise_with_vs_without_side'] = all(torch.equal(cache.layers[li].keys, KR[li][0]) and torch.equal(cache.layers[li].values, KR[li][1]) for li in FULL)
        L2_ = lin_states(cache); SMK['deltanet_bitwise'] = all(torch.equal(L2_[i][0], LR[i][0]) and torch.equal(L2_[i][1], LR[i][1]) for i in LR); del KR, LR
        R97 = {}
        for l in open(f'{B}/results/r97/lvb/{v}.jsonl'):
            r = json.loads(l)
            if r['kind'] == 'q': R97[int(r['id'])] = r['lg']
    del VCc; torch.cuda.empty_cache()
    mem = [g['tiles'] for g in SECS['N'].G]; assert all([g['tiles'] for g in s.G] == mem for s in SECS.values()), 'group slots differ between sections'
    G = len(mem)
    c0 = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    rows = []; t1 = time.time(); qs = qof(v)[:args.smoke] if args.smoke else qof(v)
    with torch.no_grad():
        for i in qs:
            x = QALL[i]; sid = suffix(x, post_q); ev = (min(x['ev_a'], x['ev_b']), max(x['ev_a'], x['ev_b']))
            evt_raw = {t for t, (a, b) in enumerate(T) if a < ev[1] + 1e-6 and b > ev[0]}; evg = [g for g, mm in enumerate(mem) if evt_raw & set(mm)]
            qi = q83.index(i); s0, s1 = [int(w) for w in own[qi]]; evt = [t for t, (a, b) in enumerate(T) if a < s1 and b > s0]; assert evt, i
            g85 = [g for g, mm in enumerate(mem) if set(evt) & set(mm)]
            non = [g for g in range(G) if g not in evg]; rng = np.random.default_rng(int(i) * 7 + 98)
            rands = [sorted(rng.choice(non, min(len(evg), len(non)), replace=False).tolist()) for _ in range(NRAND)]
            LG = {'none': qp(cache, mp, sid)}
            for sec in SOFT: LG[f'{sec}_all'] = qp(cache, mp, sid, *SECS[sec].section())
            for b in BSB:
                for sec in ('N', 'NX', 'O'): LG[f'{sec}_ev_b{b}'] = qp(cache, mp, sid, *SECS[sec].section(boost=evg, b=b))
                for r_, rs in enumerate(rands): LG[f'N_rand{r_}_b{b}'] = qp(cache, mp, sid, *SECS['N'].section(boost=rs, b=b))
            # masked diagnostics
            LG['mask_qonly_prefixpos'] = qp(c0, QMP, sid); LG['mask_qonly_streampos'] = qp(c0, mp, sid)
            for sec in SOFT:
                kv, Lseg = seg_pass(c0, QMP, [seg_emb(sec, t) for t in evt]); LG[f'mask_L2_{sec}'] = qp(c0, QMP + Lseg, sid, kv)
                LG[f'mask_L3_{sec}'] = qp(c0, mp, sid, catkv([RAW[sec][t] for t in evt]))
                LG[f'mask_L4_{sec}'] = qp(c0, mp, sid, catkv([SECS[sec].G[g] for g in g85]))
                LG[f'mask_L4r_{sec}'] = qp(c0, mp, sid, catkv([SECS[sec].G[g] for g in evg])) if evg else LG['mask_qonly_streampos']
            if args.smoke:
                for k, k97 in (('mask_L2_N', 'kvonly_new_own'), ('mask_L2_NX', 'kvonly_new_oth'), ('mask_L2_O', 'kvonly_old_own'), ('mask_qonly_prefixpos', 'qonly')):
                    SMK.setdefault(f'{k}_vs_ovo97_maxabs', []).append(round(float(np.abs(np.array(LG[k]) - np.array(R97[i][k97])).max()), 4))
                    SMK.setdefault(f'{k}_vs_ovo97_same_letter', []).append(bool(np.argmax(LG[k]) == np.argmax(R97[i][k97])))
                if i == qs[0]:
                    E, BZ = SECS['N'].section(boost=evg, b=0.0); SMK['boost0_equals_all'] = qp(cache, mp, sid, E, BZ) == LG['N_all']
            rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], nC=nC, ev=list(ev), evg=evg, evt=evt, g85=g85, G=G, rands=rands, lg=LG))
    tim['reads'] = round(time.time() - t1, 1)
    info = dict(budget=st, ntiles=len(T), G=G, merges=SECS['N'].n_merge, other_video=u, P=P, mp=mp)
    vrow = dict(kind='video', video=v, nC=nC, sec=tim, info=info, smoke_checks=SMK, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in ('none', 'N_all', 'NX_all', 'O_all', 'N_ev_b2', 'mask_qonly_prefixpos', 'mask_L2_N', 'mask_L3_N', 'mask_L4_N')}
    print(v, 'chunks', nC, 'q', len(qs), 'times', tim, 'total', round(time.time() - t0, 1), 'GB', vrow['gb_peak'], 'right', right, 'smoke', SMK, 'G', G, 'budget', st, flush=True)
    del S, cache, c0, SECS, RAW; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE', flush=True)
