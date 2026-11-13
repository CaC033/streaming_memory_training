"""ovo-85 LVBench transfer (copy of m84.py; only C0 = ovo-70 B1 base is streamed; new reads insert projector soft tokens before the question).
Original m84 docstring follows.
ovo-84 (2026-11-06): recent-10-minute uniform buffer inside the bounded per-head base (ovo-70 B1), same bytes. No training.
ovo-51's 20 videos / 314 q, questions at the video end. Per video, in one job, three streams (same vision features, same seed):
  C0 = B1 base: per-(layer, KV head) retention by later-use (ovo-65 rule), old store only in layers 3/7/11/15 with old capacity
       2 x (min(M, seen) - P - recent); layers 19/23/27/31 keep only prefix + recent window (also while encoding).
  C1 = C0 + buffer in layers 3/7/11/15: 30-s segments, per segment 32 vision tokens evenly spread in time (same for all heads, the
       stream's own K/V). A token leaving the recent window that is a buffer token of a segment whose end is within the last WIN s goes
       to the buffer (not the old competition). When a segment's end falls behind now - WIN its buffer tokens re-enter the old
       competition with their recent-window score (layers with old capacity) or are dropped (layers without). Early old capacity is
       reduced by the current buffer count.
  C2 = buffer in all 8 full layers; early old capacity reduced by 2 x buffer count (late layers' extra bytes taken from early).
Reads: C0; C1; C1m (C1 stream, buffer masked at answer); C2; C3 (C2 stream, buffer masked at answer). Attention shares of the last
question token on prefix / old / recent / buffer per layer.
Smoke: B0 (8-layer average, this code) vs m79.stream78 verbatim (same job) and vs r79 B8192 file; C2 with an empty buffer vs C0 on
the first --check_stop chunks; buffer content invariant every step; masked read vs read with buffer columns removed."""
import os, sys, json, time, math, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--videos', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--nq', type=int, default=128); ap.add_argument('--seed_index', default='r47_seed_index.json')
ap.add_argument('--M', type=int, default=8192); ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--win', type=int, default=600); ap.add_argument('--seg', type=int, default=30); ap.add_argument('--per', type=int, default=32)
ap.add_argument('--modes', default='C0'); ap.add_argument('--ckpt', required=True); ap.add_argument('--r84', default='results/r84/v'); ap.add_argument('--check_stop', type=int, default=0)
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
KM, LAB, SH = {}, {}, {}
_att78 = m78lib.attn78
def attn84(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if not (BST['on'] and li in FULL and (li in KM or li in LAB)): return _att78(module, query, key, value, attention_mask, **kw)
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk = query.shape[1], key.shape[1]; rep = Hq // Hk
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    m = torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > nc + i, float('-inf'))[None, None]
    if li in KM:
        km = KM[li]; assert km.shape == (nc,), (km.shape, nc)
        m = m.clone(); m[..., :nc] = m[..., :nc].masked_fill(km[None, None, None, :], float('-inf'))
    sc_ = kw.get('scaling', getattr(module, 'scaling', None)); BST['calls'] += 1
    if li in LAB:
        lab = LAB[li]; assert lab.shape == (nc,), (lab.shape, nc)
        s = (key[0].float().repeat_interleave(rep, 0) @ query[0, :, -1].float()[:, :, None]).squeeze(-1) * sc_ + m[0, 0, -1].float()[None]
        a = torch.softmax(s, -1)[:, :nc]
        SH[li] = [round(float((a * (lab == t)).sum(-1).mean()), 5) for t in range(4)]; del s, a
    return m78lib._sdpa(module, query, key, value, m, dropout=0.0, scaling=sc_, is_causal=False)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn84
def att_(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
NKV = None
m78ns = globals()
# ---------------- m79.stream78, verbatim except the unused stash (track = empty set); smoke reference for B0 ----------------
@torch.no_grad()
def stream78(S, seed, VCc, nsched, WN):
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; C = len(FULL) * NKV
    cache = fwd(S, 0, P, None)
    tok = torch.arange(P, device=DEV)[None].repeat(C, 1); use = torch.zeros(C, P, device=DEV); scr = torch.zeros(C, P, device=DEV)
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV); nold = 0
    for k in range(nC):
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
            nold += nf
        nrec = int((kind == 2).sum())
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
            nold = cap_old
    lay = [dict(P=P, old=nold, buf=0, rec=nrec) for _ in FULL]
    return cache, lay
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
@torch.no_grad()
def read_removed(cache, mp, qi, lab):
    """buffer columns physically removed, plain read (check for the masked read)."""
    orig = kv_of(cache)
    for li in FULL: assert lab[li].shape[0] == orig[li][0].shape[2], (li, lab[li].shape, orig[li][0].shape)
    try:
        set_kv(cache, {li: (orig[li][0][:, :, lab[li] != 3], orig[li][1][:, :, lab[li] != 3]) for li in FULL}); return read78(cache, mp, qi['sid'], qi['tsp'])[0]
    finally: set_kv(cache, orig)
# ---------------- ovo-85: projector soft tokens
import torch.nn as nn, torch.nn.functional as Fn
D_ = 4096; M_ = 8
import memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND; B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
class Proj(nn.Module):
    def __init__(s, scale, hid=2048):
        super().__init__(); s.ln = nn.LayerNorm(D_, elementwise_affine=False); s.l1 = nn.Linear(D_, hid); s.l2 = nn.Linear(hid, M_ * D_)
        s.gain = nn.Parameter(torch.ones(D_)); s.drop = nn.Dropout(0.1); s.scale = scale
    def forward(s, x):
        h = s.l2(s.drop(Fn.gelu(s.l1(s.ln(x))))).view(-1, M_, D_)
        return (h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * s.scale * s.gain).to(torch.bfloat16)
PROJ = {}
for ent in args.ckpt.split(':'):   # name=path entries separated by ':' (no commas: sbatch --export)
    nm, pth = ent.split('=') if '=' in ent else ('p', ent)
    ck = torch.load(pth, map_location='cpu'); sc = float(ck.pop('VIS_RMS'))
    p_ = Proj(sc).to(DEV); p_.load_state_dict({k: v.float() for k, v in ck.items() if not k.startswith('head.')}); p_.eval(); PROJ[nm] = p_
print('projectors', {k: v.scale for k, v in PROJ.items()}, flush=True)
EMB = model.get_input_embeddings()
NPZ = {}
def npz(v):
    if v not in NPZ: NPZ[v] = dict(np.load(f'{B}/results/r83/v/{v}.npz'))
    return NPZ[v]
def tiles_over(v, s0, s1):
    z = npz(v); return [k for k, (a, b) in enumerate(z['tiles']) if a < s1 and b > s0]
@torch.no_grad()
def soft_of(proj, X): return list(proj(torch.from_numpy(np.stack(X).astype(np.float32)).to(DEV)))
def soft_sets(v, i):
    """evidence tiles / same-video other segment tiles / other-video segment tiles / evidence tiles per-second mean / own2 single vector."""
    z = npz(v); qi = list(z['qids']).index(i); s0, s1 = [int(u) for u in z['own'][qi]]; c0, c1 = [int(u) for u in z['ctrl'][qi]]
    ev = tiles_over(v, s0, s1); ct = tiles_over(v, c0, c1)
    u = [w for w in VALL if i in list(npz(w)['oth_qids'])]; assert len(u) == 1 and u[0] != v, (i, u); zu = npz(u[0]); oi = list(zu['oth_qids']).index(i); o0, o1 = [int(x) for x in zu['oth'][oi]]
    ot = tiles_over(u[0], o0, o1); T = z['tiles']; f = lambda zz, ks: [zz['tile'][k].astype(np.float32) for k in ks]
    X = dict(ev=f(z, ev), ctrl=f(z, ct), oth=f(zu, ot), evsec=[z['sec'][int(T[k][0]):int(T[k][1])].astype(np.float32).mean(0) for k in ev], own2=[z['own2'][qi].astype(np.float32)])
    S = {nm: {k: soft_of(p_, x) for k, x in X.items()} for nm, p_ in PROJ.items()}
    return S, dict(ev=[int(s0), int(s1)], ev_tiles=[[int(x) for x in T[k]] for k in ev], n=dict((k, len(x)) for k, x in X.items()), oth_video=u[0], ctrl_overlap=len(set(ev) & set(ct)))
@torch.no_grad()
def read_soft(cache, mp, softs, sid):
    """[<|vision_start|> 8 soft <|vision_end|>] per block, then the question suffix, appended after the stream at positions mp+1..; cache restored."""
    st = lin_states(cache); orig = kv_of(cache); BST.update(on=True, calls=0)
    try:
        parts = []
        for s in softs: parts += [EMB(torch.tensor([VSTART], device=DEV)), s, EMB(torch.tensor([VEND], device=DEV))]
        parts.append(EMB(sid)); e = torch.cat(parts)[None]; Lq = e.shape[1]
        p = (mp + 1 + torch.arange(Lq, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        assert BST['calls'] == len(FULL), BST['calls']
        return lscore(out.last_hidden_state[0, -1]).float().cpu()
    finally:
        BST['on'] = False; set_kv(cache, orig); set_lin(cache, st)
@torch.no_grad()
def prefix_cache():
    ids = torch.tensor(proc.tokenizer.encode(pre_q, add_special_tokens=False), device=DEV)
    c = lm(input_ids=ids[None], position_ids=torch.arange(len(ids), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    return c, len(ids) - 1
QC, QMP = prefix_cache()
def one_video(v, Bc):
    global NKV
    t0 = time.time(); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); mp = maxpos(S, nC - 1); P = S['P']; tim = {}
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
    Ntot = ends[-1]; tchk = torch.full((Ntot,), -1, dtype=torch.long, device=DEV)
    for k, (a, b) in enumerate(S['spans']): tchk[a:b] = k
    tseg = torch.where(tchk >= 0, tchk // args.seg, torch.full_like(tchk, -10 ** 6)); isbuf = torch.zeros(Ntot, dtype=torch.bool, device=DEV)
    SMK = {}; INFO = {}
    SS = {i: soft_sets(v, i) for i in qs}
    t1 = time.time(); cache, lay, st, tot = stream84(S, seed, VCc, 'C0', nsched, isbuf, tseg); tim['stream_C0'] = round(time.time() - t1, 1)
    lab = labels(lay); t1 = time.time()
    for i in qs:
        q = QI[i]; sets, inf = SS[i]; INFO[i] = inf
        q['R']['C0'] = read84(cache, mp, q, lab, False)[0]
        for nm in PROJ:
            for k in ('ev', 'ctrl', 'oth', 'evsec', 'own2'): q['R'][f'{nm}_{k}'] = read_soft(cache, mp, sets[nm][k], q['sid'])
            q['R'][f'{nm}_evonly'] = read_soft(QC, QMP, sets[nm]['ev'], q['sid'])
        q['R']['qonly'] = read_soft(QC, QMP, [], q['sid'])
        if args.smoke and i == qs[0]:
            SMK['read_soft_empty_vs_read78_maxabs'] = float((read_soft(cache, mp, [], q['sid']) - read78(cache, mp, q['sid'], q['tsp'])[0]).abs().max())
    tim['reads'] = round(time.time() - t1, 1)
    if args.smoke:
        f84 = f'{args.r84}/{v}.jsonl'
        if os.path.exists(f84):
            r84 = {r['id']: r['lg']['C0'] for r in map(json.loads, open(f84)) if r['kind'] == 'q'}
            SMK['C0_vs_r84_C0_maxabs'] = max(float((QI[i]['R']['C0'] - torch.tensor(r84[i])).abs().max()) for i in qs)
            SMK['C0_vs_r84_argmax_agree'] = sum(int(QI[i]['R']['C0'].argmax()) == int(np.argmax(r84[i])) for i in qs)
        print('SMOKE', v, SMK, {i: INFO[i] for i in qs[:3]}, flush=True)
    del cache; torch.cuda.empty_cache()
    rows = []
    for i in qs:
        qi = QI[i]; x = QALL[i]
        rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], ev=[x['ev_a'], x['ev_b']], nC=nC, info=INFO[i], lg={k: [round(float(u), 4) for u in r] for k, r in qi['R'].items()}))
    vrow = dict(kind='video', video=v, nC=nC, P=P, sec=tim, info=dict(C0=dict(st, layout_end=lay)), smoke_checks=SMK, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), smoke=args.smoke, gpu=torch.cuda.get_device_name(0))
    f = f'{OD}/v/{v}.jsonl'
    with open(f + '.tmp', 'w') as fo:
        for r_ in rows: fo.write(json.dumps(r_) + '\n')
        fo.write(json.dumps(vrow) + '\n')
    os.replace(f + '.tmp', f)
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in sorted(rows[0]['lg'])}
    print(v, 'chunks', nC, 'q', len(qs), 'times', tim, 'total', round(time.time() - t0, 1), 'GB', vrow['gb_peak'], 'right', right, flush=True)
    del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, 'modes', MODES, flush=True)
from concurrent.futures import ThreadPoolExecutor
todo = [v for v in vids if not os.path.exists(f'{OD}/v/{v}.jsonl')]
EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(cpu_full, todo[0])} if todo else {}
for j, v in enumerate(todo):
    Bc = fut.pop(v).result()
    if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(cpu_full, todo[j + 1])
    one_video(v, Bc); del Bc
print('ALL_DONE', flush=True)

