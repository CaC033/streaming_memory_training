"""ovo-87 diagnostic copy of m86.py (c0, c1, c4 with representation captures; see CAPTURE notes in stream86). Original docstring:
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
ap.add_argument('--modes', default='c0,c1,c4'); ap.add_argument('--ref86', default='results/r86/v'); ap.add_argument('--check_stop', type=int, default=0)
ap.add_argument('--ckpt', default='results/r85/ckpt/abl_distill.pt')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m78lib import *
import m78lib
import torch, numpy as np
OD = os.path.abspath(args.outdir); os.makedirs(OD, exist_ok=True)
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
KM, LAB, SH, BIAS, GRP, GM = {}, {}, {}, {}, {}, {}
BST['bias_calls'] = 0
_att78 = m78lib.attn78
def attn84(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    bz = BIAS.get(li) if li in FULL else None
    if not (li in FULL and (bz is not None or (BST['on'] and (li in KM or li in LAB)))): return _att78(module, query, key, value, attention_mask, **kw)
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
def stream86(S, seed, VCc, nsched, cfg, segs, cond=None, bounds=()):
    """as stream84 mode C0 (no buffer), plus the segment section. Returns cache, layout, stats, totals, mp_end."""
    torch.manual_seed(seed); pos0 = S['pos'].clone(); BIAS.clear()
    try:
        nC = len(S['spans']); P = S['P']; WN = args.recent; fac = FAC['C0']; SL = cfg['layers']; cap = cfg['cap']
        segat = {}
        for kend, soft, w in segs: segat.setdefault(kend, []).append((soft, w))
        cache = fwd(S, 0, P, None)
        otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
        rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
        G = []; st = dict(n_ins=0, n_merge=0, max_seg=0, inv_checks=0, over_sched_max=-10 ** 9, merge_sims=[]); totals = []; mp_end = None
        CP = CAPT[cond] = dict(kcos=np.full((nC, NL8), np.nan, np.float32), vcos=np.full((nC, NL8), np.nan, np.float32), dn=[], seg=[])
        bset = set(bounds)
        for k in range(nC):
            a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
            cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
            # CAPTURE (2a): KV of 16 evenly spaced tokens of this chunk as written (all 8 full layers); keys un-rotated by the insert shift
            si = torch.linspace(0, L - 1, 16, device=DEV).round().long(); shift = GW * st['n_ins']
            for j, li in enumerate(FULL):
                Kc = cache.layers[li].keys[:, :, -L:][:, :, si]; Vc = cache.layers[li].values[:, :, -L:][:, :, si]
                if shift: Kc = rot_keys(Kc, torch.full((3, 16), -shift, device=DEV))
                if cond == 'c0': KV0[(k, j)] = (Kc.half().cpu(), Vc.half().cpu())
                elif (k, j) in KV0:
                    K0, V0 = KV0[(k, j)]
                    CP['kcos'][k, j] = float(Fn.cosine_similarity(Kc.float(), K0.to(DEV).float(), dim=-1).mean()); CP['vcos'][k, j] = float(Fn.cosine_similarity(Vc.float(), V0.to(DEV).float(), dim=-1).mean())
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
                capj = max(0, fac[j] * base - nsj); nc_ = ctok.shape[1]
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
            if k in bset:   # CAPTURE (2b): DeltaNet recurrent state at this 30-s boundary (before any insert)
                rel = []
                for li in LIN:
                    Rs = cache.layers[li].recurrent_states
                    if cond == 'c0': DN0[(k, li)] = Rs.half().cpu(); rel.append(0.0)
                    else: R0 = DN0[(k, li)].to(DEV).float(); rel.append(float((Rs.float() - R0).norm() / R0.norm().clamp_min(1e-6)))
                CP['dn'].append((k, rel))
            for soft, w in segat.get(k, []):      # ---- segment insertion after this tile's last chunk
                mp_now = int(S['pos'][:, :, :b].max()) if mp_end is None or mp_end < int(S['pos'][:, :, :b].max()) else mp_end
                e = torch.cat([EMB(torch.tensor([VSTART], device=DEV)), soft, EMB(torch.tensor([VEND], device=DEV))])[None]
                p = (mp_now + 1 + torch.arange(GW, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
                ho = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True, output_hidden_states=True)
                # CAPTURE (1): soft tokens in-stream vs isolated (ovo-85 training context: prefix + <vs> soft <ve>, no frames)
                hs_s = torch.stack([h[0, 1:1 + M_] for h in ho.hidden_states]).float()          # (33, 8, D)
                kv_s = [(cache.layers[li].keys[:, :, -GW:][:, :, 1:1 + M_], cache.layers[li].values[:, :, -GW:][:, :, 1:1 + M_]) for li in FULL]
                pid = torch.tensor(PRE87, device=DEV); ei = torch.cat([EMB(pid), EMB(torch.tensor([VSTART], device=DEV)), soft, EMB(torch.tensor([VEND], device=DEV))])[None]
                pi = torch.arange(ei.shape[1], device=DEV).view(1, 1, -1).expand(3, 1, -1)
                _bz = dict(BIAS); BIAS.clear()      # isolated pass has no stream cache: no segment bias
                try: hi = lm(inputs_embeds=ei, position_ids=pi, use_cache=True, output_hidden_states=True)
                finally: BIAS.update(_bz)
                o0 = len(PRE87) + 1; hs_i = torch.stack([h[0, o0:o0 + M_] for h in hi.hidden_states]).float()
                kv_i = [(hi.past_key_values.layers[li].keys[:, :, o0:o0 + M_], hi.past_key_values.layers[li].values[:, :, o0:o0 + M_]) for li in FULL]
                dlt = torch.full((3, M_), o0 - (mp_now + 2), device=DEV)       # stream positions mp_now+2.. -> isolated positions o0..
                kc = [float(Fn.cosine_similarity(rot_keys(ks, dlt).float(), ki_.float(), dim=-1).mean()) for (ks, _), (ki_, _) in zip(kv_s, kv_i)]
                vc = [float(Fn.cosine_similarity(vs.float(), vi.float(), dim=-1).mean()) for (_, vs), (_, vi) in zip(kv_s, kv_i)]
                CP['seg'].append(dict(k=k, hcos=Fn.cosine_similarity(hs_s, hs_i, dim=-1).cpu().numpy().astype(np.float16), kcos=np.array(kc, np.float16), vcos=np.array(vc, np.float16),
                                      h_s=hs_s[HSEL].mean(1).half().cpu().numpy(), h_i=hs_i[HSEL].mean(1).half().cpu().numpy(),
                                      kv_s=torch.stack([torch.stack([rot_keys(ks, dlt).mean(2).flatten(), vs.mean(2).flatten()]) for ks, vs in kv_s]).half().cpu().numpy(),
                                      kv_i=torch.stack([torch.stack([ki_.mean(2).flatten(), vi.mean(2).flatten()]) for ki_, vi in kv_i]).half().cpu().numpy()))
                del ho, hi
                S['pos'][:, :, b:] += GW; mp_end = mp_now + GW
                ns = GW * len(G)
                for j, li in enumerate(FULL):
                    Lr = cache.layers[li]; N_ = Lr.keys.shape[2]; no = otok[j].shape[1]; nsj = ns if j in SL else 0
                    assert N_ == P + no + nsj + len(rtok) + GW, (N_, P, no, nsj, len(rtok))
                    s0 = P + no + nsj
                    idx = torch.cat([torch.arange(s0, device=DEV), torch.arange(N_ - GW, N_, device=DEV), torch.arange(s0, N_ - GW, device=DEV)]) if j in SL else torch.arange(N_ - GW, device=DEV)
                    Lr.keys = Lr.keys[:, :, idx]; Lr.values = Lr.values[:, :, idx]
                G.append(dict(c=1, w=np.asarray(w, np.float64))); st['n_ins'] += 1
                while GW * len(G) > cap:
                    Wn = np.stack([g['w'] / np.linalg.norm(g['w']) for g in G]); sims = (Wn[:-1] * Wn[1:]).sum(1); g_ = int(np.argmax(sims)); st['merge_sims'].append(round(float(sims[g_]), 4))
                    c1, c2 = G[g_]['c'], G[g_ + 1]['c']
                    for j, li in enumerate(FULL):
                        if j not in SL: continue
                        Lr = cache.layers[li]; o = P + otok[j].shape[1] + GW * g_
                        for X in ('keys', 'values'):
                            T_ = getattr(Lr, X); mg = ((c1 * T_[:, :, o:o + GW].float() + c2 * T_[:, :, o + GW:o + 2 * GW].float()) / (c1 + c2)).to(T_.dtype)
                            keep = torch.cat([torch.arange(o + GW, device=DEV), torch.arange(o + 2 * GW, T_.shape[2], device=DEV)])
                            T_ = T_.clone(); T_[:, :, o:o + GW] = mg; setattr(Lr, X, T_[:, :, keep])
                    G[g_] = dict(c=c1 + c2, w=(c1 * G[g_]['w'] + c2 * G[g_ + 1]['w']) / (c1 + c2)); del G[g_ + 1]; st['n_merge'] += 1
                ns = GW * len(G); assert ns <= max(cap, 0) and sum(g['c'] for g in G) == st['n_ins'], (ns, cap)
                st['max_seg'] = max(st['max_seg'], ns)
                set_bias(cache, P, otok, G, SL)
            ns = GW * len(G); tot = 0
            for j, li in enumerate(FULL):
                N_ = cache.layers[li].keys.shape[2]; assert N_ == P + otok[j].shape[1] + (ns if j in SL else 0) + len(rtok); tot += N_
            st['inv_checks'] += 1; st['over_sched_max'] = max(st['over_sched_max'], tot - NL8 * nsched[k]); totals.append(tot)
            for li, bz in BIAS.items(): assert bz.shape[0] == cache.layers[li].keys.shape[2]
        for j in range(NL8): assert bool((otok[j][:, 1:] > otok[j][:, :-1]).all())
        ns = GW * len(G)
        lay = [dict(P=P, old=int(otok[j].shape[1]), buf=(ns if j in SL else 0), rec=len(rtok)) for j in range(NL8)]
        mp_last = int(S['pos'].max()); mp_end = max(mp_last, mp_end) if mp_end is not None else mp_last
        st.update(groups_end=len(G), counts_end=[g['c'] for g in G], seg_layers=sorted(SL), entries_total_end=totals[-1], entries_per_layer_end=[P + d['old'] + d['buf'] + d['rec'] for d in lay])
        st['merge_sims'] = st['merge_sims'][:400]
        return cache, lay, st, totals, mp_end
    finally:
        S['pos'] = pos0
PRE87 = proc.tokenizer.encode(pre_q, add_special_tokens=False); HSEL = list(range(0, 33, 4))
CAPT, KV0, DN0 = {}, {}, {}
@torch.no_grad()
def read_full(cache, mp, qi, lab, grp):
    """answer pass as read84 (same LAB/BIAS path) + per-group segment masses + residual stream at the answer position (all 33) + option-token means."""
    LAB.update(lab); GRP.update(grp); SH.clear(); GM.clear(); st0 = lin_states(cache); orig = kv_of(cache)
    try:
        lg, opt = read78(cache, mp, qi['sid'], qi['tsp']); sh = {li: SH[li] for li in FULL}; gm = {li: GM.get(li, torch.zeros(0)).numpy() for li in FULL}
        BST.update(on=True, calls=0)
        L = len(qi['sid']); e = model.get_input_embeddings()(qi['sid'][None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        o = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True, output_hidden_states=True)
        res = torch.stack([h[0, -1] for h in o.hidden_states]).half().cpu().numpy(); lg2 = lscore(o.last_hidden_state[0, -1]).float().cpu()
    finally:
        BST['on'] = False; set_kv(cache, orig); set_lin(cache, st0); LAB.clear(); GRP.clear(); SH.clear(); GM.clear()
    return lg, sh, gm, res, opt.numpy(), float((lg2 - lg).abs().max())
def grp_cols(lay, st):
    """column -> segment group id (time order) for the segment section of each layer, -1 elsewhere."""
    out = {}
    for j, li in enumerate(FULL):
        d = lay[j]; g = torch.full((d['P'] + d['old'] + d['buf'] + d['rec'],), -1, dtype=torch.long)
        if d['buf']: g[d['P'] + d['old']:d['P'] + d['old'] + d['buf']] = torch.arange(d['buf']) // GW
        out[li] = g.to(DEV)
    return out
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
    CAPT.clear(); KV0.clear(); DN0.clear()
    SEGS = {src: seg_list(v, nC, src) for src in ('own', 'other')}; bounds = [kend for kend, _, _ in SEGS['own']]
    T, _ = tiles_for(v, nC); OUT = dict(tiles=np.array(T), bounds=np.array(bounds), qids=np.array(qs), gt=np.array([QALL[i]['gt'] for i in qs]),
                                        ev=np.array([[min(QALL[i]['ev_a'], QALL[i]['ev_b']), max(QALL[i]['ev_a'], QALL[i]['ev_b'])] for i in qs], np.float32))
    SMK = {}
    for M_ in MODES:
        cfg = CFG[M_]; t1 = time.time()
        cache, lay, st, tot, mp_end = stream86(S, seed, VCc, nsched, cfg, SEGS[cfg['src']] if cfg['src'] else [], cond=M_, bounds=bounds)
        tim[f'stream_{M_}'] = round(time.time() - t1, 1); t1 = time.time()
        lab = labels(lay); grp = grp_cols(lay, st); R = []
        for i in qs: R.append(read_full(cache, mp_end, QI[i], lab, grp))
        for i, r_ in zip(qs, R): QI[i]['R'][M_] = r_[0]
        tim[f'reads_{M_}'] = round(time.time() - t1, 1); SMK[f'{M_}_read_full_vs_read78_maxabs'] = max(r_[5] for r_ in R)
        C = CAPT[M_]; OUT[f'{M_}_lg'] = np.stack([r_[0].numpy() for r_ in R]); OUT[f'{M_}_res'] = np.stack([r_[3] for r_ in R]); OUT[f'{M_}_opt'] = np.stack([r_[4] for r_ in R]).astype(np.float16)
        OUT[f'{M_}_sh'] = np.array([[r_[1][li] for li in FULL] for r_ in R], np.float32)
        G_ = max([len(r_[2][li]) for r_ in R for li in FULL] + [0]); gm = np.zeros((len(R), NL8, G_), np.float32)
        for a_, r_ in enumerate(R):
            for j, li in enumerate(FULL): gm[a_, j, :len(r_[2][li])] = r_[2][li]
        OUT[f'{M_}_gm'] = gm; OUT[f'{M_}_counts'] = np.array(st['counts_end'] or [0]); OUT[f'{M_}_kcos'] = C['kcos']; OUT[f'{M_}_vcos'] = C['vcos']
        OUT[f'{M_}_dn_k'] = np.array([k for k, _ in C['dn']]); OUT[f'{M_}_dn'] = np.array([r for _, r in C['dn']], np.float32).reshape(len(C['dn']), -1)
        if C['seg']:
            for key in ('hcos', 'kcos', 'vcos', 'h_s', 'h_i', 'kv_s', 'kv_i'): OUT[f'{M_}_seg_{key}'] = np.stack([d[key] for d in C['seg']])
            OUT[f'{M_}_seg_k'] = np.array([d['k'] for d in C['seg']])
        OUT[f'{M_}_info'] = np.array(json.dumps({k_: v_ for k_, v_ in st.items() if k_ != 'merge_sims'}))
        BIAS.clear(); del cache; torch.cuda.empty_cache()
    f86 = f'{args.ref86}/{v}.jsonl'
    if os.path.exists(f86):
        r86 = {r['id']: r['lg']['c0'] for r in map(json.loads, open(f86)) if r['kind'] == 'q'}
        SMK['c0_vs_ovo86_c0_maxabs'] = max(float((QI[i]['R']['c0'] - torch.tensor(r86[i])).abs().max()) for i in qs)
        SMK['c0_vs_ovo86_c0_rounded_equal'] = all([round(float(u), 4) for u in QI[i]['R']['c0']] == r86[i] for i in qs)
        r86b = {r['id']: r['lg'] for r in map(json.loads, open(f86)) if r['kind'] == 'q'}
        for M_ in ('c1', 'c4'): SMK[f'{M_}_vs_ovo86_maxabs'] = max(float((QI[i]['R'][M_] - torch.tensor(r86b[i][M_])).abs().max()) for i in qs)
    OUT['smoke_checks'] = np.array(json.dumps(SMK)); OUT['gpu'] = np.array(torch.cuda.get_device_name(0)); OUT['sec'] = np.array(json.dumps(tim)); OUT['nC'] = np.array(nC)
    fn = f'{OD}/{v}.npz'; np.savez(fn + '.tmp.npz', **OUT); os.replace(fn + '.tmp.npz', fn)
    print(v, 'chunks', nC, 'q', len(qs), 'times', tim, 'total', round(time.time() - t0, 1), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), 'smoke', SMK, flush=True)
    del S, VCc; KV0.clear(); DN0.clear(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, 'modes', MODES, flush=True)
from concurrent.futures import ThreadPoolExecutor
todo = [v for v in vids if not os.path.exists(f'{OD}/{v}.npz')]
EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(cpu_full, todo[0])} if todo else {}
for j, v in enumerate(todo):
    Bc = fut.pop(v).result()
    if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(cpu_full, todo[j + 1])
    one_video(v, Bc); del Bc
print('ALL_DONE', flush=True)
