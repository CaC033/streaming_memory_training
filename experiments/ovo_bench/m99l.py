"""ovo-99 stages 3 / 4 on LVBench: the trained-in-system projector in the real system.
Stream = carved B1 (8,192 detail budget; segment section 512 entries per layer, 10 per segment = <|vision_start|> + 8 soft tokens +
<|vision_end|>); segment KV written at the end of each 30-s tile by a side forward from the current stream state (stream restored);
merged group = mean of its tiles' KV (smallest-summed-count adjacent merge, as training). Tiles: results/r83/v (ovo-51 videos) or
results/r92/tiles. Other video = next video of the list (cycled tile indices), side-forwarded from THIS stream (same slots).
--mode s3 (ovo-51's 20 videos / 314 q): sections N = new projector own, NX = new other, O = ovo-97 projector own, OX = ovo-97 other.
  Full-system reads (stream prompt prefix, question at the stream end): none, N, NX, O, OX (all groups).
  Masked (detail store + window masked, ovo-85 full prompt prefix; evidence = ovo-83 'own'-span tiles): q-only at both positions; per
  section L2 = segment KV computed right after the prefix (ovo-97 path), L3 = stream-time KV of the evidence tiles unmerged, L4 = merged
  groups containing an evidence tile, L4r = merged groups overlapping the raw evidence span.
--mode s4 (all 103 videos / 1,549 q): sections N, NX; reads none, N, NX."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--mode', default='s3'); ap.add_argument('--ckpt', default='results/r99/train/final.pt'); ap.add_argument('--outdir', default='')
ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
import m90lib, memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND; CAPSEG, GWS = 512, 10; GMAX = CAPSEG // GWS
OD = f"{B}/{args.outdir or ('results/r99/lvb314' if args.mode == 's3' else 'results/r99/lvbfull')}"; os.makedirs(OD, exist_ok=True)
S51 = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
VALL = S51 if args.mode == 's3' else sorted({x['video_rel'] for x in QALL.values()})
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
ckn = args.ckpt if os.path.exists(f'{B}/{args.ckpt}') else 'results/r97/ckpt/kvonly_distill.pt'   # smoke before training: stand-in
PJ = {'N': load_proj(f'{B}/{ckn}', 8)}
if args.mode == 's3': PJ['O'] = load_proj(f'{B}/results/r97/ckpt/kvonly_distill.pt', 8)
for p_ in PJ.values(): p_.eval()
def tiles_of(v):
    f = f'{B}/results/r83/v/{v}.npz' if v in S51 else f'{B}/results/r92/tiles/{v}.npz'; z = np.load(f); return z
def groups_for(nT):
    G = []
    for t in range(nT):
        G.append([t])
        while len(G) > GMAX:
            cs = [len(G[i]) + len(G[i + 1]) for i in range(len(G) - 1)]; g_ = int(np.argmin(cs)); G[g_] = G[g_] + G[g_ + 1]; del G[g_ + 1]
    return G
def gmean(RAW, mem): return {li: (torch.stack([RAW[t][li][0] for t in mem]).float().mean(0).to(torch.bfloat16), torch.stack([RAW[t][li][1] for t in mem]).float().mean(0).to(torch.bfloat16)) for li in FULL}
def catkv(items): return {li: (torch.cat([x[li][0] for x in items], 2), torch.cat([x[li][1] for x in items], 2)) for li in FULL}
def qp(cache, mp, sid, E=None):
    BZ = {li: torch.zeros(E[li][0].shape[2], device=DEV) for li in FULL} if E is not None else None
    return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]
@torch.no_grad()
def seg_pass(cache, pos0, embs):
    st = lin_states(cache); orig = kv_of(cache); N0 = {li: orig[li][0].shape[2] for li in FULL}; BST.update(on=True, calls=0)
    try:
        e = torch.cat(embs)[None]; L = e.shape[1]; p = (pos0 + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        return {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}, L
    finally:
        BST['on'] = False; set_kv(cache, orig); set_lin(cache, st)
pq = torch.tensor(proc.tokenizer.encode(pre_q, add_special_tokens=False), device=DEV); QMP = len(pq) - 1
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    z = tiles_of(v); T = [(int(a), int(b)) for a, b in z['tiles']]; keep = [t for t, (a, b) in enumerate(T) if b <= nC]; T = [T[t] for t in keep]
    Wo = z['tile'].astype(np.float32)[keep]
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; zu = tiles_of(u); Wx = zu['tile'].astype(np.float32)[np.arange(len(T)) % len(zu['tile'])]
    kends = [b - 1 for a, b in T]; nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; seed = int(SIDX[v]); nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    with torch.no_grad():
        SOFT = {'N': PJ['N'](torch.from_numpy(Wo).to(DEV)), 'NX': PJ['N'](torch.from_numpy(Wx).to(DEV))}
        if args.mode == 's3': SOFT.update(O=PJ['O'](torch.from_numpy(Wo).to(DEV)), OX=PJ['O'](torch.from_numpy(Wx).to(DEV)))
    RAW = {k: [None] * len(T) for k in SOFT}; SIDE_AT = {}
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
                RAW[src][t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                set_lin(cache, st_lin)
    SMK = {}
    if args.smoke:
        cR, _, _ = stream90(S, seed, VCc, nsched, nsec); KR = {li: (cR.layers[li].keys.clone(), cR.layers[li].values.clone()) for li in FULL}; LR = lin_states(cR); del cR; torch.cuda.empty_cache()
    t1 = time.time(); cache, lay, st = stream90(S, seed, VCc, nsched, nsec, hook=hook); tim['stream'] = round(time.time() - t1, 1)
    if args.smoke:
        SMK['stream_kv_bitwise_with_vs_without_side'] = all(torch.equal(cache.layers[li].keys, KR[li][0]) and torch.equal(cache.layers[li].values, KR[li][1]) for li in FULL)
        L2_ = lin_states(cache); SMK['deltanet_bitwise'] = all(torch.equal(L2_[i][0], LR[i][0]) and torch.equal(L2_[i][1], LR[i][1]) for i in LR); del KR, LR
    del VCc; torch.cuda.empty_cache()
    G = groups_for(len(T)); GM = {k: [gmean(RAW[k], mem) for mem in G] for k in SOFT}; ALL = {k: catkv(GM[k]) for k in SOFT}
    if args.mode == 's3':
        z83 = np.load(f'{B}/results/r83/v/{v}.npz'); q83 = [int(x) for x in z83['qids']]; own = z83['own']
        c0 = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    rows = []; t1 = time.time(); qs = qof(v)[:args.smoke] if args.smoke else qof(v)
    with torch.no_grad():
        for i in qs:
            x = QALL[i]; sid = suffix(x, post_q); LG = {'none': qp(cache, mp, sid)}
            for k in SOFT: LG[f'{k}_all'] = qp(cache, mp, sid, ALL[k])
            rw = dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], nC=nC)
            if args.mode == 's3':
                ev = (min(x['ev_a'], x['ev_b']), max(x['ev_a'], x['ev_b'])); evt_raw = {t for t, (a, b) in enumerate(T) if a < ev[1] + 1e-6 and b > ev[0]}
                evg = [g for g, mm in enumerate(G) if evt_raw & set(mm)]; qi = q83.index(i); s0, s1 = [int(w) for w in own[qi]]
                evt = [t for t, (a, b) in enumerate(T) if a < s1 and b > s0]; assert evt, i; g85 = [g for g, mm in enumerate(G) if set(evt) & set(mm)]
                LG['mask_qonly_prefixpos'] = qp(c0, QMP, sid); LG['mask_qonly_streampos'] = qp(c0, mp, sid)
                for k in SOFT:
                    kv, Lseg = seg_pass(c0, QMP, [seg_emb(k, t) for t in evt]); LG[f'mask_L2_{k}'] = qp(c0, QMP + Lseg, sid, kv)
                    LG[f'mask_L3_{k}'] = qp(c0, mp, sid, catkv([RAW[k][t] for t in evt]))
                    LG[f'mask_L4_{k}'] = qp(c0, mp, sid, catkv([GM[k][g] for g in g85]))
                    LG[f'mask_L4r_{k}'] = qp(c0, mp, sid, catkv([GM[k][g] for g in evg])) if evg else LG['mask_qonly_streampos']
                rw.update(ev=list(ev), evg=evg, evt=evt, g85=g85)
            rw['lg'] = LG; rows.append(rw)
    tim['reads'] = round(time.time() - t1, 1)
    info = dict(budget=st, ntiles=len(T), G=len(G), other_video=u, P=P, mp=mp)
    vrow = dict(kind='video', video=v, nC=nC, sec=tim, info=info, smoke_checks=SMK, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke, ckpt=ckn)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in rows[0]['lg'] if not k.startswith('mask_L4r')}
    print(v, 'chunks', nC, 'q', len(qs), 'times', tim, 'total', round(time.time() - t0, 1), 'GB', vrow['gb_peak'], 'right', right, 'smoke', SMK, 'G', len(G), 'budget', st, flush=True)
    del S, cache, RAW, GM, ALL; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
if not args.smoke: open(f'{OD}/.part{args.part}', 'w').write('done')
print('ALL_DONE', flush=True)
