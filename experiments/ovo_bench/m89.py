"""ovo-89 (2026-11-07): segment section CARVED OUT of the bounded budget (equal total entries to the base at every chunk). Copy of m88.py.
Side write exactly as ovo-88: after each 30-s tile the 8 soft tokens (ovo-85 distill projector; <|vision_start|> + 8 + <|vision_end|> = 10 entries)
run as a side forward from the current stream state; their K/V at the 8 full-attention layers go to a segment section outside the stream
(adjacent merge by WeMM cosine, count-weighted means, log(count) bias); the DeltaNet/conv state and the caches are restored, so later frames never
attend to segments. NEW: the segment section is paid for by the detail (old) stores of layers 3/7/11/15: with ns = current segment entries per
layer (same in all 8 layers), each early layer's old capacity = (the base stream's old count in that layer at the same chunk) - 2*ns (= its share of 8*ns over 4 layers); right after a side write the
early old stores are trimmed (lowest kept score first) to the new capacity, so at every chunk stream entries + 8*ns <= the base stream's entries
(asserted at every chunk against the base stream run in the same job). Streams per video: base (no segments), cap 1024, cap 512, cap 256; the
cap-1024 stream also side-writes an other-video section (same group count, so the same carve) as a content control.
Reads on each capped stream: none (reduced detail store, no segments) / all / all with segment-logit offset -1, -2, -3 / all with the segment
attention share capped at 10% or 20% (per layer, head and question token: segment mass rescaled to the cap, the rest renormalised) / top-5 and
top-10 groups by cos(WeMM question+options vector, group vector); cap 1024 also: other-video all. Smoke: the base stream run twice in the job
(KV, DeltaNet state and answer scores bitwise), per-chunk budget assertion, own/other group counts equal.
--- m88 docstring follows ---
ovo-88 (2026-11-07): KV-only segment write, stream untouched (copy of m87/m86). After each 30-s tile the 8 soft tokens (ovo-85 distill projector,
<|vision_start|> + 8 + <|vision_end|> = 10 entries) are run as a SIDE forward from the current stream state; their K/V at the 8 full-attention
layers go to a segment section kept outside the cache (cap 1024 entries per layer, adjacent merge by WeMM cosine, count-weighted slot means,
log(count) bias); the DeltaNet/conv state and the full-attention caches are restored, so the stream equals the base. Reads (one stream per
video): base / A own all / B other-video all / C own top-1 by cos(question text vector, group vector) / D own top-3 / Dq top-3 by
question+options / E own 3 random groups (5 draws) / F own groups overlapping the evidence. Original m87 docstring:
ovo-86 (2026-11-07): segment soft tokens written into the bounded stream (LVBench, ovo-51's 20 videos / 314 q). Copy of m84.py.
Base = ovo-84 condition 0 (ovo-70 B1). After each 30-s tile [a, b) of ovo-83 (results/r83/v tiles) ends (chunk b-1 processed and its
eviction done), <|vision_start|> + 8 soft tokens (ovo-85 distill-only projector on the tile's WeMM vector) + <|vision_end|> are fed
through all 32 layers at the next positions (later chunk positions shift by +10). In full-attention layers that store segments their
10 entries go to a segment section [prefix | old | SEG | recent], never scored/evicted; when entries > cap, the most similar adjacent
pair (cosine of count-weighted WeMM vectors) is merged slot-wise (count-weighted mean of K and V), count kept, log(count) logit bias.
Old capacity in segment layers = fac * base - current segment entries. Layers that do not store segments drop the 10 entries at once.
Conditions: c0 base; c1 own cap 1024 all 8 layers; c2 cap 512; c3 cap 256; c4 other-video tiles cap 1024; c5 own cap 1024 layers 3/7/11/15.
Smoke: c0 (stream86, no segments) vs stream84 'C0' bitwise (KV + answer scores); invariants asserted every step."""
import os, sys, json, time, math, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--videos', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--nq', type=int, default=128); ap.add_argument('--seed_index', default='r47_seed_index.json')
ap.add_argument('--M', type=int, default=8192); ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--win', type=int, default=600); ap.add_argument('--seg', type=int, default=30); ap.add_argument('--per', type=int, default=32)
ap.add_argument('--modes', default='c0'); ap.add_argument('--ref86', default='results/r86/v'); ap.add_argument('--cap', type=int, default=1024); ap.add_argument('--check_stop', type=int, default=0)
ap.add_argument('--ckpt', default='results/r85/ckpt/abl_distill.pt'); ap.add_argument('--caps', default='1024:512:256')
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
MODES = [m for m in args.modes.split(',') if m]
NL8 = len(FULL)
FAC = {'B0': [1] * 8, 'C0': [2] * 4 + [0] * 4, 'C1': [2] * 4 + [0] * 4, 'C2': [2] * 4 + [0] * 4, 'C2e': [2] * 4 + [0] * 4}
BUFL = {'B0': [], 'C0': [], 'C1': [0, 1, 2, 3], 'C2': list(range(8)), 'C2e': list(range(8))}
DED = {'B0': [0] * 8, 'C0': [0] * 8, 'C1': [1] * 4 + [0] * 4, 'C2': [2] * 4 + [0] * 4, 'C2e': [2] * 4 + [0] * 4}
# ---------------- read-time attention wrapper: optional per-layer column mask (same for all heads) + attention shares ----------------
KM, LAB, SH, BIAS, GRP, GM, SCAP = {}, {}, {}, {}, {}, {}, {}
BST['bias_calls'] = 0; BST['scap_calls'] = 0; BST['scap_over'] = 0; BST['scap_n'] = 0
_att78 = m78lib.attn78
def attn84(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    bz = BIAS.get(li) if li in FULL else None
    if not (li in FULL and (bz is not None or li in SCAP or (BST['on'] and (li in KM or li in LAB)))): return _att78(module, query, key, value, attention_mask, **kw)
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk = query.shape[1], key.shape[1]; rep = Hq // Hk
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    m = torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > nc + i, float('-inf'))[None, None]
    if bz is not None:
        assert bz.shape == (nc,), (li, bz.shape, nc); m = m.clone(); m[..., :nc] = m[..., :nc] + bz.to(m.dtype)[None, None, None, :]; BST['bias_calls'] += 1
    if li in KM:
        km = KM[li]; assert km.shape == (nc,), (km.shape, nc)
        m = m.clone(); m[..., :nc] = m[..., :nc].masked_fill(km[None, None, None, :], float('-inf'))
    sc_ = kw.get('scaling', getattr(module, 'scaling', None))
    if BST['on']: BST['calls'] += 1
    if li in SCAP:       # ovo-89: explicit attention with the segment share capped per head and query token
        capf, segm = SCAP[li]; assert segm.shape == (nc,), (segm.shape, nc)
        s = (query[0].float() @ key[0].float().repeat_interleave(rep, 0).transpose(-1, -2)) * sc_ + m[0].float()
        p = torch.softmax(s, -1); del s
        seg = torch.zeros(nk, dtype=torch.bool, device=query.device); seg[:nc] = segm
        mass = (p * seg.float()).sum(-1, keepdim=True); over = mass > capf
        fs = torch.where(over, capf / mass.clamp_min(1e-12), torch.ones_like(mass)); fo = torch.where(over, (1 - capf) / (1 - mass).clamp_min(1e-12), torch.ones_like(mass))
        p = p * torch.where(seg[None, None, :], fs, fo); BST['scap_calls'] += 1; BST['scap_over'] += int(over.sum()); BST['scap_n'] += over.numel()
        if li in LAB:
            lab = LAB[li]; a = p[:, -1, :nc]; SH[li] = [round(float((a * (lab == t)).sum(-1).mean()), 5) for t in range(4)]
            if li in GRP:
                g = GRP[li]; am = a.mean(0); ok = g >= 0; GM[li] = torch.zeros(int(g.max()) + 1, device=a.device).index_add_(0, g[ok], am[ok]).cpu()
        out = (p @ value[0].float().repeat_interleave(rep, 0)).to(query.dtype)[None].transpose(1, 2).contiguous(); del p
        return out, None
    if li in LAB:
        lab = LAB[li]; assert lab.shape == (nc,), (lab.shape, nc)
        s = (key[0].float().repeat_interleave(rep, 0) @ query[0, :, -1].float()[:, :, None]).squeeze(-1) * sc_ + m[0, 0, -1].float()[None]
        a = torch.softmax(s, -1)[:, :nc]
        SH[li] = [round(float((a * (lab == t)).sum(-1).mean()), 5) for t in range(4)]
        if li in GRP:
            g = GRP[li]; am = a.mean(0); ok = g >= 0; GM[li] = torch.zeros(int(g.max()) + 1 if bool(ok.any()) else 0, device=a.device).index_add_(0, g[ok], am[ok]).cpu() if bool(ok.any()) else torch.zeros(0)
        del s, a
    return m78lib._sdpa(module, query, key, value, m, dropout=0.0, scaling=sc_, is_causal=False)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn84
def att_(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
NKV = None
m78ns = globals()
# ---------------- per-layer stream with buffer ----------------
@torch.no_grad()
def stream84(S, seed, VCc, mode, nsched, isbuf, tseg, ncs=None):
    """cache per layer j = [prefix | old_j (per head, token order) | buffer (layers in BUFL[mode]; same tokens for all heads) | recent]."""
    torch.manual_seed(seed)
    nC = len(S['spans']) if ncs is None else ncs; P = S['P']; WN = args.recent; fac, bl, ded = FAC[mode], set(BUFL[mode]), DED[mode]
    cache = fwd(S, 0, P, None)
    E0 = torch.zeros(NKV, 0, dtype=torch.long, device=DEV)
    otok = [E0.clone() for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    btok = torch.zeros(0, dtype=torch.long, device=DEV); bscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    st = dict(nb_max=0, n_evict=0, rejoin=0, dropped_exit=0, over_sched_max=-10 ** 9, inv_checks=0); totals = []
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        nprev = len(rtok)
        rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        mrec = torch.cat([torch.ones(nprev, dtype=torch.bool, device=DEV), torch.zeros(L, dtype=torch.bool, device=DEV)]); nm_ = nprev
        H = CAP['H']
        for j, li in enumerate(FULL):
            ruse[j] = torch.cat([ruse[j], torch.zeros(NKV, L, device=DEV)], 1)
            a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys)
            if nm_:
                o = P + otok[j].shape[1] + (len(btok) if j in bl else 0); ix = o + mrec.nonzero().squeeze(1)
                ruse[j][:, mrec] += a_[:, :, ix].sum(1).view(NKV, -1, nm_).sum(1)
            del a_
        nf = 0
        while True:   # recent-window rule (as m69 / m79)
            rc = rchk[nf:]; rchunks = torch.unique(rc)
            if len(rc) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); nf += int((rc == kk).sum())
        lv = rtok[:nf]; now = k + 1; nrec = len(rtok) - nf
        inwin = lambda t: (tseg[t] + 1) * args.seg > now - args.win
        lb = (isbuf[lv] & inwin(lv)) if bl else torch.zeros(nf, dtype=torch.bool, device=DEV)
        ex = (~inwin(btok)) if len(btok) else torch.zeros(0, dtype=torch.bool, device=DEV)
        nb_new = int((~ex).sum()) + int(lb.sum()); nb_old = len(btok)
        base = max(0, nsched[k] - P - nrec); tot = 0
        for j, li in enumerate(FULL):
            Lr = cache.layers[li]; no = otok[j].shape[1]; nbj = nb_old if j in bl else 0; N_ = Lr.keys.shape[2]
            assert N_ == P + no + nbj + len(rtok), (N_, P, no, nbj, len(rtok))
            lbj = lb if j in bl else torch.zeros(nf, dtype=torch.bool, device=DEV)
            r0 = P + no + nbj; li_old = (~lbj).nonzero().squeeze(1)
            ctok = [otok[j], lv[li_old][None].expand(NKV, -1)]; ccol = [P + torch.arange(no, device=DEV)[None].expand(NKV, -1), (r0 + li_old)[None].expand(NKV, -1)]
            cscr = [oscr[j], ruse[j][:, :nf][:, li_old]]
            if j in bl and bool(ex.any()):
                ei = ex.nonzero().squeeze(1)
                if fac[j] > 0:
                    ctok.append(btok[ei][None].expand(NKV, -1)); ccol.append((P + no + ei)[None].expand(NKV, -1)); cscr.append(bscr[j][:, ei]); st['rejoin'] += len(ei)
                else: st['dropped_exit'] += len(ei)
            ctok = torch.cat(ctok, 1); ccol = torch.cat(ccol, 1); cscr = torch.cat(cscr, 1)
            cap = max(0, fac[j] * base - ded[j] * nb_new); nc_ = ctok.shape[1]
            if nc_ > cap:
                ki = cscr.topk(cap, dim=1).indices if cap > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV); st['n_evict'] += 1
            else: ki = torch.arange(nc_, device=DEV)[None].expand(NKV, -1)
            ki = ki.gather(1, ctok.gather(1, ki).argsort(1))           # token order
            kept_b = (P + no + (~ex).nonzero().squeeze(1)) if j in bl else torch.zeros(0, dtype=torch.long, device=DEV)
            new_b = (r0 + lbj.nonzero().squeeze(1)) if j in bl else torch.zeros(0, dtype=torch.long, device=DEV)
            cols = torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), ccol.gather(1, ki), torch.cat([kept_b, new_b, r0 + nf + torch.arange(nrec, device=DEV)])[None].expand(NKV, -1)], 1)
            if cols.shape[1] != N_ or not bool((cols == torch.arange(N_, device=DEV)[None]).all()):
                ix = cols[None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
            otok[j] = ctok.gather(1, ki); oscr[j] = cscr.gather(1, ki)
            if j in bl: bscr[j] = torch.cat([bscr[j][:, ~ex], ruse[j][:, :nf][:, lb]], 1)
            ruse[j] = ruse[j][:, nf:]; tot += Lr.keys.shape[2]
        btok = torch.cat([btok[~ex], lv[lb]]); rtok = rtok[nf:]; rchk = rchk[nf:]
        if bl and (k % 50 == 0 or k == nC - 1):   # buffer invariant: exactly the buffer tokens that left the recent window, segment in window
            al = torch.arange(P, int(rtok[0]), device=DEV); exp_ = al[isbuf[al] & inwin(al)]
            assert len(exp_) == len(btok) and bool((exp_ == btok).all()), (k, len(exp_), len(btok)); st['inv_checks'] += 1
        st['nb_max'] = max(st['nb_max'], len(btok)); st['over_sched_max'] = max(st['over_sched_max'], tot - NL8 * nsched[k]); totals.append(tot)
    for j in range(NL8): assert bool((otok[j][:, 1:] > otok[j][:, :-1]).all())
    lay = [dict(P=P, old=int(otok[j].shape[1]), buf=(len(btok) if j in bl else 0), rec=len(rtok)) for j in range(NL8)]
    segc = torch.bincount(tseg[btok], minlength=1).tolist() if len(btok) else []
    st.update(nb_end=len(btok), buf_per_seg_end={int(s): int(c) for s, c in enumerate(segc) if c}, entries_total_end=totals[-1] if totals else 0,
              entries_per_layer_end=[P + d['old'] + d['buf'] + d['rec'] for d in lay])
    return cache, lay, st, totals
def cpu_full(v):
    V = Vid(v, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return Bc
def labels(lay):
    out = {}
    for j, li in enumerate(FULL):
        d = lay[j]; out[li] = torch.cat([torch.zeros(d['P'], dtype=torch.int8), torch.ones(d['old'], dtype=torch.int8), torch.full((d['buf'],), 3, dtype=torch.int8), torch.full((d['rec'],), 2, dtype=torch.int8)]).to(DEV)
    return out
@torch.no_grad()
def read84(cache, mp, qi, lab, mask_buf):
    LAB.update(lab); SH.clear()
    if mask_buf:
        for li, lb_ in lab.items():
            if bool((lb_ == 3).any()): KM[li] = lb_ == 3
    try: lg, _ = read78(cache, mp, qi['sid'], qi['tsp']); sh = {li: SH[li] for li in FULL}
    finally: LAB.clear(); KM.clear(); SH.clear()
    return lg, sh
# ---------------- ovo-86: projector and tiles
import torch.nn as nn, torch.nn.functional as Fn
import memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND; B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
D_, M_ = 4096, 8
class Proj(nn.Module):
    def __init__(s, scale, hid=2048):
        super().__init__(); s.ln = nn.LayerNorm(D_, elementwise_affine=False); s.l1 = nn.Linear(D_, hid); s.l2 = nn.Linear(hid, M_ * D_)
        s.gain = nn.Parameter(torch.ones(D_)); s.drop = nn.Dropout(0.1); s.scale = scale
    def forward(s, x):
        h = s.l2(s.drop(Fn.gelu(s.l1(s.ln(x))))).view(-1, M_, D_)
        return (h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * s.scale * s.gain).to(torch.bfloat16)
_ck = torch.load(args.ckpt, map_location='cpu'); _sc = float(_ck.pop('VIS_RMS'))
PROJ = Proj(_sc).to(DEV); PROJ.load_state_dict({k: v.float() for k, v in _ck.items() if not k.startswith('head.')}); PROJ.eval()
EMB = model.get_input_embeddings()
CFG = {'c0': dict(src=None, cap=0, layers=set()), 'c1': dict(src='own', cap=1024, layers=set(range(8))), 'c2': dict(src='own', cap=512, layers=set(range(8))),
       'c3': dict(src='own', cap=256, layers=set(range(8))), 'c4': dict(src='other', cap=1024, layers=set(range(8))), 'c5': dict(src='own', cap=1024, layers={0, 1, 2, 3})}
GW = 2 + M_      # entries per segment group
def tiles_for(v, nC):
    z = np.load(f'{B}/results/r83/v/{v}.npz'); T = [(int(a), int(b)) for a, b in z['tiles']]; W = z['tile'].astype(np.float32)
    keep = [t for t, (a, b) in enumerate(T) if b <= nC]; return [T[t] for t in keep], W[keep]
@torch.no_grad()
def seg_list(v, nC, src):
    T, Wo = tiles_for(v, nC)
    if src == 'own': Wv = Wo
    else:
        u = VALL[(VALL.index(v) + 1) % len(VALL)]; zu = np.load(f'{B}/results/r83/v/{u}.npz'); Wu = zu['tile'].astype(np.float32); Wv = Wu[np.arange(len(T)) % len(Wu)]
    soft = PROJ(torch.from_numpy(Wv).to(DEV))
    return [(b - 1, soft[t], Wv[t]) for t, (a, b) in enumerate(T)]
def set_bias(cache, P, otok, G, SL):
    """log(count) bias on segment columns of merged groups; BIAS absent for a layer when every count is 1 (original attention path)."""
    BIAS.clear()
    if not G or max(g['c'] for g in G) == 1: return
    for j, li in enumerate(FULL):
        if j not in SL: continue
        N_ = cache.layers[li].keys.shape[2]; bz = torch.zeros(N_, dtype=torch.float32, device=DEV); o = P + otok[j].shape[1]
        for g_, g in enumerate(G):
            if g['c'] > 1: bz[o + GW * g_:o + GW * (g_ + 1)] = math.log(g['c'])
        BIAS[li] = bz
@torch.no_grad()
def stream88(S, seed, VCc, nsched, cfg, segs, carve=False, btot=None):
    """as stream84 mode C0 (no buffer), plus the segment section. Returns cache, layout, stats, totals, mp_end."""
    torch.manual_seed(seed); pos0 = S['pos'].clone(); BIAS.clear(); OLDS.clear()
    try:
        nC = len(S['spans']); P = S['P']; WN = args.recent; fac = FAC['C0']; SL = cfg['layers']; cap = cfg['cap']
        segat = {}
        for kend, soft, w in segs: segat.setdefault(kend, []).append((soft, w))
        cache = fwd(S, 0, P, None)
        otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
        rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
        G = []; st = dict(n_ins=0, n_merge=0, max_seg=0, inv_checks=0, over_sched_max=-10 ** 9, merge_sims=[]); totals = []; mp_end = None
        for k in range(nC):
            a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
            cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
            nprev = len(rtok); ns = GW * len(G)
            rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
            mrec = torch.cat([torch.ones(nprev, dtype=torch.bool, device=DEV), torch.zeros(L, dtype=torch.bool, device=DEV)])
            H = CAP['H']
            for j, li in enumerate(FULL):
                ruse[j] = torch.cat([ruse[j], torch.zeros(NKV, L, device=DEV)], 1)
                a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys)
                if nprev:
                    o = P + otok[j].shape[1] + (ns if j in SL else 0); ix = o + mrec.nonzero().squeeze(1)
                    ruse[j][:, mrec] += a_[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1)
                del a_
            nf = 0
            while True:
                rc = rchk[nf:]; rchunks = torch.unique(rc)
                if len(rc) <= WN or len(rchunks) <= 1: break
                kk = int(rchunks.min()); nf += int((rc == kk).sum())
            lv = rtok[:nf]; nrec = len(rtok) - nf; base = max(0, nsched[k] - P - nrec)
            for j, li in enumerate(FULL):
                Lr = cache.layers[li]; no = otok[j].shape[1]; nsj = ns if j in SL else 0; N_ = Lr.keys.shape[2]
                assert N_ == P + no + nsj + len(rtok), (N_, P, no, nsj, len(rtok))
                r0 = P + no + nsj
                ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1); ccol = torch.cat([P + torch.arange(no, device=DEV)[None].expand(NKV, -1), (r0 + torch.arange(nf, device=DEV))[None].expand(NKV, -1)], 1)
                cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)
                capj = max(0, fac[j] * base - nsj) if not (carve and fac[j] > 0) else max(0, min(fac[j] * base, carve[k][j]) - 2 * NSEC()); nc_ = ctok.shape[1]
                ki = cscr.topk(capj, dim=1).indices if nc_ > capj else torch.arange(nc_, device=DEV)[None].expand(NKV, -1)
                if nc_ > capj and capj == 0: ki = torch.zeros(NKV, 0, dtype=torch.long, device=DEV)
                ki = ki.gather(1, ctok.gather(1, ki).argsort(1))
                cols = torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), ccol.gather(1, ki), (P + no + torch.arange(nsj, device=DEV))[None].expand(NKV, -1),
                                  (r0 + nf + torch.arange(nrec, device=DEV))[None].expand(NKV, -1)], 1)
                if cols.shape[1] != N_ or not bool((cols == torch.arange(N_, device=DEV)[None]).all()):
                    ix = cols[None, :, :, None]
                    Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
                otok[j] = ctok.gather(1, ki); oscr[j] = cscr.gather(1, ki); ruse[j] = ruse[j][:, nf:]
            rtok = rtok[nf:]; rchk = rchk[nf:]
            set_bias(cache, P, otok, G, SL)
            if k in SIDE_AT:       # ---- ovo-88: side forward of this tile's soft tokens; KV kept outside the stream; stream state restored
                st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}
                mp_now = int(S['pos'][:, :, :b].max())
                p = (mp_now + 1 + torch.arange(GW, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
                for src, (soft, w, t) in SIDE_AT[k].items():
                    e = torch.cat([EMB(torch.tensor([VSTART], device=DEV)), soft, EMB(torch.tensor([VEND], device=DEV))])[None]
                    lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
                    kv = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                    for li in FULL:
                        assert cache.layers[li].keys.shape[2] == N0[li] + GW
                        cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                    set_lin(cache, st_lin)
                    SECS[src].add(kv, w, t)
                if carve:          # ovo-89: trim early-layer detail stores to the capacity after this write (lowest kept score first)
                    for j, li in enumerate(FULL):
                        if fac[j] == 0: continue
                        capj = max(0, min(fac[j] * base, carve[k][j]) - 2 * NSEC()); no = otok[j].shape[1]
                        if no <= capj: continue
                        ki = oscr[j].topk(capj, dim=1).indices if capj > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV)
                        ki = ki.gather(1, otok[j].gather(1, ki).argsort(1)); Lr = cache.layers[li]
                        cols = torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), P + ki, (P + no + torch.arange(len(rtok), device=DEV))[None].expand(NKV, -1)], 1)
                        ix = cols[None, :, :, None]
                        Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
                        otok[j] = otok[j].gather(1, ki); oscr[j] = oscr[j].gather(1, ki); st['n_trim'] = st.get('n_trim', 0) + 1
                    if 'other' in SECS and SECS['other'].n_ins: assert len(SECS['other'].G) == len(SECS['own'].G)
            ns = GW * len(G); tot = 0
            for j, li in enumerate(FULL):
                N_ = cache.layers[li].keys.shape[2]; assert N_ == P + otok[j].shape[1] + (ns if j in SL else 0) + len(rtok); tot += N_
            if carve: tot += NL8 * NSEC()
            OLDS.append([int(otok[j].shape[1]) for j in range(NL8)])
            if btot is not None:
                assert tot <= btot[k], ('budget', k, tot, btot[k]); st['over_base_max'] = max(st.get('over_base_max', -10 ** 9), tot - btot[k])
            st['inv_checks'] += 1; st['over_sched_max'] = max(st['over_sched_max'], tot - NL8 * nsched[k]); totals.append(tot)
            for li, bz in BIAS.items(): assert bz.shape[0] == cache.layers[li].keys.shape[2]
        for j in range(NL8): assert bool((otok[j][:, 1:] > otok[j][:, :-1]).all())
        ns = GW * len(G)
        lay = [dict(P=P, old=int(otok[j].shape[1]), buf=(ns if j in SL else 0), rec=len(rtok)) for j in range(NL8)]
        mp_last = int(S['pos'].max()); mp_end = max(mp_last, mp_end) if mp_end is not None else mp_last
        st.update(groups_end=len(G), counts_end=[g['c'] for g in G], entries_total_end=totals[-1], entries_per_layer_end=[P + d['old'] + d['buf'] + d['rec'] for d in lay])
        st['merge_sims'] = st['merge_sims'][:400]
        return cache, lay, st, totals, mp_end
    finally:
        S['pos'] = pos0

class SegSec:
    """segment section outside the stream: groups of GW entries per full-attention layer; adjacent merge by WeMM cosine when entries > cap."""
    def __init__(s, cap): s.cap = cap; s.G = []; s.n_ins = 0; s.n_merge = 0; s.max_entries = 0; s.sims = []
    def add(s, kv, w, t):
        s.G.append(dict(K={li: kv[li][0] for li in FULL}, V={li: kv[li][1] for li in FULL}, c=1, w=np.asarray(w, np.float64), tiles=[t])); s.n_ins += 1
        while GW * len(s.G) > s.cap:
            Wn = np.stack([g['w'] / np.linalg.norm(g['w']) for g in s.G]); sims = (Wn[:-1] * Wn[1:]).sum(1); g_ = int(np.argmax(sims)); s.sims.append(round(float(sims[g_]), 4))
            a, b = s.G[g_], s.G[g_ + 1]; c1, c2 = a['c'], b['c']
            mg = lambda X, Y: ((c1 * X.float() + c2 * Y.float()) / (c1 + c2)).to(X.dtype)
            s.G[g_] = dict(K={li: mg(a['K'][li], b['K'][li]) for li in FULL}, V={li: mg(a['V'][li], b['V'][li]) for li in FULL}, c=c1 + c2,
                           w=(c1 * a['w'] + c2 * b['w']) / (c1 + c2), tiles=a['tiles'] + b['tiles']); del s.G[g_ + 1]; s.n_merge += 1
        s.max_entries = max(s.max_entries, GW * len(s.G)); assert GW * len(s.G) <= s.cap and sum(g['c'] for g in s.G) == s.n_ins
SECS, SIDE_AT = {}, {}
OLDS = []
NSEC = lambda: GW * len(SECS['own'].G) if 'own' in SECS else 0
@torch.no_grad()
def read_sel(cache, mp, qi, lab, sec, sel, off=0.0, scap=None):
    """answer pass over [stream cache | selected segment groups] in one softmax (log(count) bias on merged groups).
    Returns letter scores, per-layer shares (prefix/old/recent/segment) and per-layer mass on each selected group (in sel order)."""
    LAB.clear(); GRP.clear(); GM.clear(); SH.clear(); BIAS.clear()
    if sel:
        E = {li: (torch.cat([sec.G[g]['K'][li] for g in sel], 2), torch.cat([sec.G[g]['V'][li] for g in sel], 2)) for li in FULL}
        orig = with_entries(cache, E)
        cnt = torch.cat([torch.full((GW,), math.log(sec.G[g]['c']) + off) for g in sel]).to(DEV)
        for li in FULL:
            n0 = lab[li].shape[0]; LAB[li] = torch.cat([lab[li], torch.full((GW * len(sel),), 3, dtype=torch.int8, device=DEV)])
            GRP[li] = torch.cat([torch.full((n0,), -1, dtype=torch.long, device=DEV), torch.arange(len(sel), device=DEV).repeat_interleave(GW)])
            if bool((cnt != 0).any()): BIAS[li] = torch.cat([torch.zeros(n0, device=DEV), cnt])
            if scap is not None: SCAP[li] = (float(scap), LAB[li] == 3)
    else:
        orig = None; LAB.update(lab)
    try:
        lg, _ = read78(cache, mp, qi['sid'], qi['tsp']); sh = [SH[li] for li in FULL]
        gm = [GM.get(li, torch.zeros(0)).numpy().tolist() for li in FULL] if sel else []
    finally:
        if orig is not None: set_kv(cache, orig)
        LAB.clear(); GRP.clear(); GM.clear(); SH.clear(); BIAS.clear(); SCAP.clear()
    return lg, sh, gm
def ev_groups(sec, tiles, ev):
    a_, b_ = ev; evt = {t for t, (x, y) in enumerate(tiles) if x < b_ + 1e-6 and y > a_}
    return [g for g, G in enumerate(sec.G) if evt & set(G['tiles'])]
def one_video(v, Bc):
    global NKV
    t0 = time.time(); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); mp0 = maxpos(S, nC - 1); P = S['P']; tim = {}
    seed = 0 * 100003 + int(SIDX[v]); qs = qof(v)
    if args.smoke: qs = qs[:args.smoke]
    NKV = fwd(S, 0, P, None).layers[FULL[0]].keys.shape[1]; m78ns['NKV'] = NKV
    QI = {}
    for i in qs:
        x = QALL[i]; sid = suffix(x, post_q); QI[i] = dict(sid=sid, tsp=opt_spans(x, sid), R={})
    t1 = time.time(); VCc = {}
    for i0 in range(0, nC, args.block):
        ks = list(range(i0, min(i0 + args.block, nC))); visb(S, ks)
        for k in ks: VCc[k] = S['VC'].pop(k).cpu()
    tim['vision'] = round(time.time() - t1, 1); ends = [S['spans'][k][1] for k in range(nC)]; nsched = [min(args.M, e) for e in ends]
    T, _ = tiles_for(v, nC); own = seg_list(v, nC, 'own'); oth = seg_list(v, nC, 'other')
    z83 = np.load(f'{B}/results/r83/v/{v}.npz'); q83 = [int(u) for u in z83['qids']]
    nrm = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True)
    SMK = {}; R_ = {i: {} for i in qs}; SHs = {i: {} for i in qs}; SELS = {i: {} for i in qs}; info = {}
    # ---- base stream (no segments)
    SIDE_AT.clear(); SECS.clear()
    t1 = time.time(); cache, lay, st, btot, mp_end = stream88(S, seed, VCc, nsched, CFG['c0'], []); tim['stream_base'] = round(time.time() - t1, 1); bold = [list(u) for u in OLDS]
    lab = labels(lay)
    for i in qs:
        lg, sh, _ = read_sel(cache, mp_end, QI[i], lab, None, []); R_[i]['base'] = [round(float(u), 4) for u in lg]; SHs[i]['base'] = sh
    info['base'] = dict(st, layout_end=lay)
    if args.smoke:       # within-job reproduction of the base stream
        KR = {li: (cache.layers[li].keys.clone(), cache.layers[li].values.clone()) for li in FULL}; LR = lin_states(cache)
        lgR = {i: read_sel(cache, mp_end, QI[i], lab, None, [])[0] for i in qs}
        del cache; torch.cuda.empty_cache()
        c2, lay2, _, btot2, mp2 = stream88(S, seed, VCc, nsched, CFG['c0'], [])
        SMK['base_rerun_kv_bitwise'] = all(torch.equal(c2.layers[li].keys, KR[li][0]) and torch.equal(c2.layers[li].values, KR[li][1]) for li in FULL)
        L2 = lin_states(c2); SMK['base_rerun_deltanet_bitwise'] = all(torch.equal(L2[u][0], LR[u][0]) and torch.equal(L2[u][1], LR[u][1]) for u in LR)
        SMK['base_rerun_totals_layout_equal'] = btot2 == btot and lay2 == lay and mp2 == mp_end == mp0
        SMK['base_rerun_read_maxabs'] = max(float((read_sel(c2, mp2, QI[i], labels(lay2), None, [])[0] - lgR[i]).abs().max()) for i in qs)
        cache = c2; del KR, LR
    del cache; torch.cuda.empty_cache()
    # ---- capped streams
    for cap in [int(u) for u in args.caps.split(':')]:
        SECS.clear(); SIDE_AT.clear(); SECS['own'] = SegSec(cap)
        if cap == 1024: SECS['other'] = SegSec(cap)
        for t, ((kend, s_o, w_o), (_, s_x, w_x)) in enumerate(zip(own, oth)):
            SIDE_AT[kend] = {'own': (s_o, w_o, t)}
            if cap == 1024: SIDE_AT[kend]['other'] = (s_x, w_x, t)
        t1 = time.time(); cache, lay, st, tot, mp_end = stream88(S, seed, VCc, nsched, CFG['c0'], [], carve=bold, btot=btot); tim[f'stream_{cap}'] = round(time.time() - t1, 1)
        so = SECS['own']; sx = SECS.get('other'); lab = labels(lay); t1 = time.time()
        gv = nrm(np.stack([g['w'] for g in so.G])) if so.G else np.zeros((0, 4096)); allg = list(range(len(so.G)))
        for i in qs:
            x = QALL[i]; a83 = q83.index(i); tq = nrm(z83['tq'][a83].astype(np.float32)); tqo = nrm(z83['tqo'][a83].astype(np.float32))
            tqa = nrm(tq + tqo.mean(0)); ev = (min(x['ev_a'], x['ev_b']), max(x['ev_a'], x['ev_b'])); evo = ev_groups(so, T, ev)
            ranka = [int(u) for u in np.argsort(-(gv @ tqa))]
            RD = {'none': (None, [], 0.0, None), 'all': (so, allg, 0.0, None), 'off1': (so, allg, -1.0, None), 'off2': (so, allg, -2.0, None), 'off3': (so, allg, -3.0, None),
                  's10': (so, allg, 0.0, 0.10), 's20': (so, allg, 0.0, 0.20), 't5': (so, sorted(ranka[:5]), 0.0, None), 't10': (so, sorted(ranka[:10]), 0.0, None)}
            if sx is not None: RD['other'] = (sx, list(range(len(sx.G))), 0.0, None)
            for nm, (sec, sel, off, scap) in RD.items():
                lg, sh, gm = read_sel(cache, mp_end, QI[i], lab, sec, sel, off=off, scap=scap)
                R_[i][f'{cap}_{nm}'] = [round(float(u), 4) for u in lg]; SHs[i][f'{cap}_{nm}'] = sh
            SELS[i][str(cap)] = dict(t5=sorted(ranka[:5]), t10=sorted(ranka[:10]), F=evo, ngroups=len(so.G), t5_hit=bool(set(ranka[:5]) & set(evo)), t10_hit=bool(set(ranka[:10]) & set(evo)))
        tim[f'reads_{cap}'] = round(time.time() - t1, 1)
        info[str(cap)] = dict(stream=dict(st, layout_end=lay), own=dict(n_ins=so.n_ins, n_merge=so.n_merge, max_entries=so.max_entries, groups_end=len(so.G), counts_end=[g['c'] for g in so.G]),
                              other=(dict(n_ins=sx.n_ins, n_merge=sx.n_merge, groups_end=len(sx.G)) if sx is not None else None),
                              totals_minus_base=dict(max=int(max(a - b for a, b in zip(tot, btot))), min=int(min(a - b for a, b in zip(tot, btot))), end=int(tot[-1] - btot[-1])),
                              seg_entries_total_end=NL8 * GW * len(so.G), base_total_end=int(btot[-1]))
        if args.smoke: SMK[f'budget_ok_{cap}'] = all(a <= b for a, b in zip(tot, btot)); SMK[f'trims_{cap}'] = st.get('n_trim', 0)
        del cache; torch.cuda.empty_cache()
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], ev=[min(QALL[i]['ev_a'], QALL[i]['ev_b']), max(QALL[i]['ev_a'], QALL[i]['ev_b'])], nC=nC,
                 lg=R_[i], sh=SHs[i], sel=SELS[i]) for i in qs]
    info['scap'] = dict(calls=BST['scap_calls'], over=BST['scap_over'], n=BST['scap_n'])
    vrow = dict(kind='video', video=v, nC=nC, P=P, sec=tim, info=info, smoke_checks=SMK, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), smoke=args.smoke, gpu=torch.cuda.get_device_name(0))
    f = f'{OD}/v/{v}.jsonl'
    with open(f + '.tmp', 'w') as fo:
        for r_ in rows: fo.write(json.dumps(r_) + '\n')
        fo.write(json.dumps(vrow) + '\n')
    os.replace(f + '.tmp', f)
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows if k in r['lg']) for k in rows[0]['lg']}
    print(v, 'chunks', nC, 'q', len(qs), 'times', tim, 'total', round(time.time() - t0, 1), 'GB', vrow['gb_peak'], 'right', right, 'smoke', SMK,
          'budget', {k: info[k]['totals_minus_base'] for k in info if k not in ('base', 'scap')}, 'scap', info['scap'], flush=True)
    BST['scap_calls'] = BST['scap_over'] = BST['scap_n'] = 0
    SECS.clear(); SIDE_AT.clear(); del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
from concurrent.futures import ThreadPoolExecutor
todo = [v for v in vids if not os.path.exists(f'{OD}/v/{v}.jsonl')]
EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(cpu_full, todo[0])} if todo else {}
for j, v in enumerate(todo):
    Bc = fut.pop(v).result()
    if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(cpu_full, todo[j + 1])
    one_video(v, Bc); del Bc
print('ALL_DONE', flush=True)
