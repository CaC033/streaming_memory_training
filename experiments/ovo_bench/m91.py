"""ovo-91 Parts 2-3 (LVBench ovo-51 20 videos / 314 q, inference only). Projectors: untrained ovo-85 abl_distill (m=8) and ovo-90 trained
c100_m8 (projector + its 8 per-layer biases). Two KV methods, each on its own carved B1 stream (cap 512 per layer, carved exactly for its
entries per segment):
  side  = ovo-88/89 method: after each 30-s tile, <|vision_start|> + 8 soft + <|vision_end|> (10 entries) are run as a side forward from the
          current stream state (positions max+1..+10), K/V of the 8 full-attention layers kept in a segment section outside the stream, DeltaNet
          state and caches restored; adjacent merge by WeMM cosine (51 groups), count-weighted means, log(count) bias. nsec = 10*min(n, 51).
  iso   = ovo-90 method: isolated context (stream prompt prefix + 8 soft tokens, no markers), K re-rotated to max position after the tile + 1,
          merge to 64 groups, log(count) bias. nsec = 8*min(n, 64).
Sources: own tiles / other-video tiles (next video in qsel51 order, as ovo-88). Reads per question on each stream: none, untrained own/other,
trained own/other. Part 3: answer-time attention of the last suffix token (mean over heads) per full-attention layer: total mass on the
segment section and mass per segment group (evidence groups = groups containing a tile overlapping the question's evidence span)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r91/lvb'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
import m90lib, memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND
OD = f'{B}/{args.outdir}'; os.makedirs(f'{OD}/v', exist_ok=True); M, CAPSEG, GWS = 8, 512, 10
SEL = json.load(open(f'{B}/data/qsel51.json')); VALL = SEL['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
ck = torch.load(f'{B}/results/r90/runs/c100_m8/final.pt', map_location='cpu'); PT = Proj(float(ck['VIS_RMS']), M).to(DEV); PT.load_state_dict({k: v.float() for k, v in ck['proj'].items()}); PT.eval()
BT = ck['bvec'].to(DEV); P0 = load_proj(f'{B}/results/r85/ckpt/abl_distill.pt', M); P0.eval(); PJ = {'untrained': (P0, None), 'trained': (PT, BT)}
# ---- Part 3 capture: last suffix token, mean over heads, on the appended section
CAPT = {'on': False, 'gw': 0, 'out': {}}
_a90 = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn91(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if CAPT['on'] and m90lib.TRN['on'] and li in FULL and li in m90lib.TRN['bias']:
        nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk, d = query.shape[1], key.shape[1], query.shape[-1]; rep = Hq // Hk
        sc_ = kw.get('scaling', getattr(module, 'scaling', None)); bz = m90lib.TRN['bias'][li].float(); nb = bz.shape[0]
        s = torch.matmul(query[0, :, -1].float().view(Hk, rep, d), key[0].float().transpose(-1, -2)) * sc_   # (Hk, rep, nk), last token sees all keys
        s[..., nc - nb:nc] += bz; p = torch.softmax(s, -1).reshape(Hq, nk).mean(0); seg = p[nc - nb:nc]
        CAPT['out'][li] = (float(seg.sum()), seg.view(-1, CAPT['gw']).sum(1).cpu().numpy()); del s, p
    return _a90(module, query, key, value, attention_mask, **kw)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn91
class SegSec:
    """ovo-88 segment section (side forward): groups of GW entries per full-attention layer, adjacent merge by WeMM cosine when entries > cap."""
    def __init__(s, cap): s.cap = cap; s.G = []; s.n_ins = 0
    def add(s, kv, w, t):
        s.G.append(dict(K={li: kv[li][0] for li in FULL}, V={li: kv[li][1] for li in FULL}, c=1, w=np.asarray(w, np.float64), tiles=[t])); s.n_ins += 1
        while GWS * len(s.G) > s.cap:
            Wn = np.stack([g['w'] / np.linalg.norm(g['w']) for g in s.G]); sims = (Wn[:-1] * Wn[1:]).sum(1); g_ = int(np.argmax(sims))
            a, b = s.G[g_], s.G[g_ + 1]; c1, c2 = a['c'], b['c']
            mg = lambda X, Y: ((c1 * X.float() + c2 * Y.float()) / (c1 + c2)).to(X.dtype)
            s.G[g_] = dict(K={li: mg(a['K'][li], b['K'][li]) for li in FULL}, V={li: mg(a['V'][li], b['V'][li]) for li in FULL}, c=c1 + c2,
                           w=(c1 * a['w'] + c2 * b['w']) / (c1 + c2), tiles=a['tiles'] + b['tiles']); del s.G[g_ + 1]
    def section(s, bvec):
        E = {li: (torch.cat([g['K'][li] for g in s.G], 2), torch.cat([g['V'][li] for g in s.G], 2)) for li in FULL}
        cnt = torch.cat([torch.full((GWS,), math.log(g['c'])) for g in s.G]).to(DEV)
        return E, {li: cnt + (bvec[j] if bvec is not None else 0.0) for j, li in enumerate(FULL)}
def tiles(v, nC):
    z = np.load(f'{B}/results/r83/v/{v}.npz'); T = [(int(a), int(b)) for a, b in z['tiles']]; W = z['tile'].astype(np.float32)
    keep = [t for t, (a, b) in enumerate(T) if b <= nC]; return [T[t] for t in keep], W[keep]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    T, Wo = tiles(v, nC); u = VALL[(VALL.index(v) + 1) % len(VALL)]; zu = np.load(f'{B}/results/r83/v/{u}.npz'); Wx = zu['tile'].astype(np.float32)[np.arange(len(T)) % len(zu['tile'])]
    WS = {'own': Wo, 'other': Wx}; kends = [b - 1 for a, b in T]; tpos = torch.tensor([maxpos(S, ke) + 1 for ke in kends], device=DEV)
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; seed = int(SIDX[v]); pre = S['ids'][:P]
    with torch.no_grad(): SOFT = {(pn, src): pj(torch.from_numpy(WS[src]).to(DEV)) for pn, (pj, _) in PJ.items() for src in WS}
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); R_ = {i: {} for i in qs}; A_ = {i: {} for i in qs}; info = {}
    def reads(cache, tag, SEC):
        with torch.no_grad():
            for i in qs:
                x = QALL[i]; sid = suffix(x, post_q); ev = (min(x['ev_a'], x['ev_b']), max(x['ev_a'], x['ev_b'])); evt = {t for t, (a, b) in enumerate(T) if a < ev[1] + 1e-6 and b > ev[0]}
                R_[i][f'{tag}_none'] = [round(float(a), 4) for a in qpass(cache, mp, sid, lens=False, scorer=lscore)[0]]
                for key_, (E, BZ, members, gw) in SEC.items():
                    CAPT.update(on=True, gw=gw, out={}); lg = qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]; CAPT['on'] = False
                    R_[i][f'{tag}_{key_}'] = [round(float(a), 4) for a in lg]
                    evg = [g for g, mem in enumerate(members) if evt & set(mem)]
                    A_[i][f'{tag}_{key_}'] = dict(mass=[round(CAPT['out'][li][0], 5) for li in FULL], groups=[[round(float(a), 6) for a in CAPT['out'][li][1]] for li in FULL], ev_groups=evg, G=len(members))
    # ---- stream A: side forward with markers
    SECS = {(pn, src): SegSec(CAPSEG) for pn in PJ for src in WS}; SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    EV = EMB(torch.tensor([VSTART, VEND], device=DEV))
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            for (pn, src), sec in SECS.items():
                e = torch.cat([EV[:1], SOFT[(pn, src)][t], EV[1:]])[None]
                lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
                kv = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                for li in FULL:
                    assert cache.layers[li].keys.shape[2] == N0[li] + GWS
                    cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                set_lin(cache, st_lin); sec.add(kv, WS[src][t], t)
    t1 = time.time(); cA, layA, stA = stream90(S, seed, VCc, nsched, nsec_schedule(kends, nC, GWS, CAPSEG - CAPSEG % GWS), hook=hook); tim['stream_side'] = round(time.time() - t1, 1)
    SEC = {}
    for (pn, src), sec in SECS.items():
        E, BZ = sec.section(PJ[pn][1]); SEC[f'side_{pn}_{src}'] = (E, BZ, [g['tiles'] for g in sec.G], GWS)
    info['side'] = dict(budget=stA, groups={f'{pn}_{src}': len(sec.G) for (pn, src), sec in SECS.items()}, entries_end=GWS * len(SECS[('trained', 'own')].G))
    t1 = time.time(); reads(cA, 'A', SEC); tim['reads_side'] = round(time.time() - t1, 1); del cA, SEC, SECS; torch.cuda.empty_cache()
    # ---- stream B: isolated context + rotation, no markers
    t1 = time.time(); cB, layB, stB = stream90(S, seed, VCc, nsched, nsec_schedule(kends, nC, M, CAPSEG)); tim['stream_iso'] = round(time.time() - t1, 1)
    SEC = {}
    with torch.no_grad():
        for pn, (pj, bv) in PJ.items():
            for src in WS:
                gr = merge_groups(WS[src], CAPSEG // M); E, BZ = section(iso_kv(SOFT[(pn, src)], pre, tpos), gr, bv); SEC[f'iso_{pn}_{src}'] = (E, BZ, gr, M)
    info['iso'] = dict(budget=stB, groups=len(merge_groups(Wo, CAPSEG // M)), entries_end=nsec_schedule(kends, nC, M, CAPSEG)[-1])
    t1 = time.time(); reads(cB, 'B', SEC); tim['reads_iso'] = round(time.time() - t1, 1)
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=R_[i], att=A_[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, ntiles=len(T), sec=tim, info=info, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/v/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/v/{v}.jsonl.tmp', f'{OD}/v/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in rows[0]['lg']}
    print(v, 'chunks', nC, 'q', len(qs), 'times', tim, 'total', round(time.time() - t0, 1), 'right', right, 'info', info, flush=True)
    del S, VCc, cB, SEC; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/v/{v}.jsonl'): one(v)
print('ALL_DONE', flush=True)
