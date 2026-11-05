"""ovo-71 (2026-11-05): how should the coarse path be used? Diagnostic, no training. Same 20 videos / 314 q and same slow path as ovo-68
(chunk of second k every 8 s, 160x96 -> 15 tokens, independent coarse-only DeltaNet chain, pool 2048 visual entries, drop every other frame when full).
Per video, one job, one stream:
  S1  store A (gives entries per step; reference)
  C0  per-(layer, KV head) retention, 8192 entries (ovo-65 S3 / ovo-68 C0)
  C1-stream (detail capacity reduced by the own pool's entries each step) read three ways:
      D6 detail only (no pool); C1 pool in the same softmax at its time positions (ovo-68 as is);
      X1 pool as a front summary: pool keys re-rotated to a contiguous block of their own positions placed right before the first main
         chunk (frame f visual token (r, c): (st, st+r, st+c), st = P - Lc + f*G, G = max(hc, wc), Lc = nframes*G), prefix keys re-rotated
         by -Lc so they stay in front; same softmax with detail and recent window, no bias. (Equivalent to shifting the main stream and
         the question by +Lc.) Rotation applied to stored post-RoPE keys in float32 with the model's rotary embedding of the position delta.
  Q0  question only: prefix + question, no video (question positions follow the prefix).
  P1  coarse only: question read on the own slow pass cache = prefix + pool visual entries + the slow pass's own DeltaNet state.
  P2  as P1 with the next video's slow pass (this video's positions and timestamps, as ovo-68 C2).
  F1/F2/F3 (fusion of option log-softmax scores) are computed in the analysis from C0+P1, C0+P2, D6+P1.
  smoke: X1z = X1 code path with all deltas 0 (must equal C1 bit for bit); rotation round trip error.
Per question and reading: option scores; attention shares of the last token on detail / recent / coarse / evidence."""
import os, sys, json, time, math, argparse, random, zlib
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--videos', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--M', type=int, default=8192); ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--nq', type=int, default=128); ap.add_argument('--seed_index', default='r47_seed_index.json')
ap.add_argument('--bc', type=int, default=2048); ap.add_argument('--bc2', type=int, default=1024); ap.add_argument('--stride', type=int, default=8)
ap.add_argument('--ctok_lo', type=int, default=14); ap.add_argument('--ctok_hi', type=int, default=16)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m38lib import *
import torch, numpy as np, torch.nn.functional as Fn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward as _sdpa
OD = os.path.abspath(args.outdir); os.makedirs(f'{OD}/v', exist_ok=True)
SEL = json.load(open(args.qsel)); VALL = SEL['videos']; SIDX = json.load(open(args.seed_index))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
if args.videos: vids = args.videos.split(',')
elif args.smoke: vids = [sorted(VALL, key=lambda v: need[v])[0]]
else: vids = assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
VSORT = sorted(VALL); NEXTV = {v: VSORT[(i + 1) % len(VSORT)] for i, v in enumerate(VSORT)}
def R4(t): return [round(float(u), 4) for u in t]
def att_(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def group(X, tau=0.7):
    X = Fn.normalize(X.float(), dim=-1); S_ = (X @ X.T) > tau; free = torch.ones(len(X), dtype=torch.bool, device=DEV); out = []
    while free.any():
        i = int(free.nonzero()[0]); mem = free & S_[i]; mem[i] = True; out.append(mem.nonzero().squeeze(1)); free &= ~mem
    return out
def evchunks(x, nC):
    a, b = float(x['ev_a']), float(x['ev_b']); e0 = int(math.floor(a))
    evk = [k for k in range(e0, max(e0 + 1, int(math.ceil(b)))) if 0 <= k < nC]
    return evk if evk else [min(nC - 1, max(0, e0))]
NKV = None
@torch.no_grad()
def stream_A(S, seed):
    """S1: m56.stream_A without the per-head accumulator (which does not change the stream); records entries after every chunk."""
    global NKV
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; ids = S['ids']; WN = args.recent
    cache = fwd(S, 0, P, None); NKV = cache.layers[FULL[0]].keys.shape[1]
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
    score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
    isv = torch.zeros(P, dtype=torch.bool, device=DEV); tok = torch.arange(P, device=DEV); H23 = {}; VCc = {}; n1 = []; nr1 = []
    for k in range(nC):
        a, b = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; VCc[k] = S['VC'].pop(k).cpu(); L = b - a
        kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
        use = torch.cat([use, torch.zeros(L, device=DEV)]); isv = torch.cat([isv, ids[a:b] == VTOK]); tok = torch.cat([tok, torch.arange(a, b, device=DEV)])
        H = CAP['H']; H23[k] = H[23][ids[a:b] == VTOK].clone(); tot = 0
        for li in FULL: tot = tot + att_(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys).sum((0, 1))
        use += tot * ((kind == 2) & (chk != k)).float()
        keep = torch.ones(len(kind), dtype=torch.bool, device=DEV)
        while True:
            rec = kind == 2; rchunks = torch.unique(chk[rec])
            if int(rec.sum()) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); m = rec & (chk == kk); kind[m] = 4; score[m] = use[m]
        while int(keep.sum()) > args.M and bool((kind == 4).any()):
            kk = int(chk[kind == 4].min()); m = (kind == 4) & (chk == kk)
            mi = m.nonzero().squeeze(1); lv = mi[isv[mi]]; uv = use[lv]; Hk = H23.pop(kk); Gr = group(Hk)
            kind[m] = 3; keep[mi] = False
            for g in Gr:
                r = lv[g[uv[g].argmax()]]; kind[r] = 1; keep[r] = True; cnt[r] = len(g); score[r] = uv[g].sum()
        cap_ = max(0, args.M - P - int((kind == 2).sum()) - int(((kind == 4) & keep).sum())); stm = (kind == 1) & keep
        if int(stm.sum()) > cap_:
            si = stm.nonzero().squeeze(1); km = torch.zeros(len(si), dtype=torch.bool, device=DEV); km[score[si].argsort(descending=True)[:cap_]] = True
            keep[si[~km]] = False
        if not bool(keep.all()):
            ki = keep.nonzero().squeeze(1)
            for li in FULL:
                Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, ki]; Lr.values = Lr.values[:, :, ki]
            kind, chk, score, cnt, use, isv, tok = kind[ki], chk[ki], score[ki], cnt[ki], use[ki], isv[ki], tok[ki]
        assert int(kind.eq(3).sum()) == 0 and cache.layers[FULL[0]].keys.shape[2] == len(kind)
        for kk in [c for c in H23 if not bool(((chk == c) & ((kind == 2) | (kind == 4))).any())]: H23.pop(kk)
        assert len(kind) <= args.M
        n1.append(len(kind)); nr1.append(int((kind == 2).sum()))
    return cache, dict(kind=kind, chk=chk, cnt=cnt, isv=isv, tok=tok), VCc, n1, nr1
@torch.no_grad()
@torch.no_grad()
def stream_cells68(S, seed, VCc, n1, nr1, v, occ=None, cover=None):
    """ovo-65 S3 stream (identical operations when occ is None and cover is None).
    occ: per-chunk coarse entries reserved (slow pools). cover: dict(Bc, sub) -> C3 pool built from main-stream tokens."""
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; WN = args.recent; C = len(FULL) * NKV
    cache = fwd(S, 0, P, None)
    tok = torch.arange(P, device=DEV)[None].repeat(C, 1); use = torch.zeros(C, P, device=DEV); scr = torch.zeros(C, P, device=DEV)
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV); nold = 0
    deficit = 0; nev = 0; mism_rec = 0
    pool = []; stride = args.stride; ntok = cover['ntok'] if cover else 0; Fcap = (cover['Bc'] // ntok) if cover else 0; occ3 = []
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
        gone = []
        while True:
            rec = kind == 2; rchunks = torch.unique(chk[rec])
            if int(rec.sum()) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); m = rec & (chk == kk); kind[m] = 1; nf = int(m.sum())
            scr[:, m] = use[:, m]
            nold += nf; gone.append(kk)
        if cover and Fcap > 0:
            for kk in gone:
                if kk % stride: continue
                ci = (chk == kk).nonzero().squeeze(1); vi = ci[S['ids'][tok[0, ci]] == VTOK]
                sel = vi[cover['sub'][kk]]; assert len(sel) == ntok and bool((kind[sel] == 1).all())
                pool.append((kk, {li: (cache.layers[li].keys[:, :, sel].clone(), cache.layers[li].values[:, :, sel].clone()) for li in FULL}))
                kp = torch.ones(kind.shape[0], dtype=torch.bool, device=DEV); kp[sel] = False; ki = kp.nonzero().squeeze(1)
                for li in FULL:
                    Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, ki]; Lr.values = Lr.values[:, :, ki]
                tok, use, scr = tok[:, ki], use[:, ki], scr[:, ki]; kind, chk = kind[ki], chk[ki]; nold -= len(sel)
                if len(pool) > Fcap:
                    stride *= 2; pool = [p for p in pool if p[0] % stride == 0]
        oc = (occ[k] if occ is not None else 0) if not cover else len(pool) * ntok
        occ3.append(oc)
        nrec = int((kind == 2).sum()); assert bool((kind[P:P + nold] == 1).all()) and bool((kind[P + nold:] == 2).all())
        mism_rec += int(nrec != nr1[k]); cap_old = max(0, n1[k] - P - nrec - oc)
        if nold > cap_old:
            sc = scr[:, P:P + nold]
            ki = sc.topk(cap_old, dim=1).indices.sort(1).values
            N = kind.shape[0]
            full = torch.cat([torch.arange(P, device=DEV)[None].expand(C, -1), ki + P, torch.arange(P + nold, N, device=DEV)[None].expand(C, -1)], 1)
            for j, li in enumerate(FULL):
                Lr = cache.layers[li]; ix = full[j * NKV:(j + 1) * NKV][None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
            tok = tok.gather(1, full); use = use.gather(1, full); scr = scr.gather(1, full)
            kind = torch.cat([kind[:P], torch.ones(cap_old, dtype=torch.int8, device=DEV), kind[P + nold:]]); chk = torch.cat([chk[:P], torch.full((cap_old,), -2, dtype=torch.long, device=DEV), chk[P + nold:]])
            nold = cap_old; nev += 1
        deficit += max(0, n1[k] - kind.shape[0] - oc)
        assert cache.layers[FULL[0]].keys.shape[2] == kind.shape[0] == tok.shape[1]
    o = tok[:, P:P + nold]; assert bool((o[:, 1:] > o[:, :-1]).all()) if nold > 1 else True
    pl = None
    if cover:
        pl = dict(K={li: torch.cat([p[1][li][0] for p in pool], 2) if pool else None for li in FULL},
                  V={li: torch.cat([p[1][li][1] for p in pool], 2) if pool else None for li in FULL},
                  kchunk=[p[0] for p in pool for _ in range(ntok)], stride=stride, nframes=len(pool), ntok=ntok)
    return cache, dict(tok=tok, nold=nold, deficit=deficit, n_evict_steps=nev, recent_mismatch=mism_rec, occ_end=occ3[-1], occ_max=max(occ3)), pl
def cpu_full(v):
    V = Vid(v, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    wh = dims(V.x0['w'], V.x0['h'], args.ctok_lo, args.ctok_hi); ks = list(range(0, V.nC, args.stride)); CB = {}
    for nm, src in (('own', v), ('oth', NEXTV[v])):
        Vs = Vid(src, wh=wh); kk = [k % Vs.nC for k in ks]; fr = Vs.frames(kk); assert fr.shape[1:3] == (wh[1], wh[0]), fr.shape
        CB[nm] = build_inp(fr, ks, V.nC); CB[nm]['src'] = src; CB[nm]['src_nC'] = Vs.nC
    Bc['coarse'] = CB; Bc['cwh'] = wh; Bc['cks'] = ks; Bc['mwh'] = (V.W, V.H); return Bc
def gpuS(Bc):
    S = build_gpu(Bc); S['ks'] = Bc['ks']; return S
pre_q, post_q = qprefix()
# ---------------- one SDPA wrapper for every reading (as m65.attn65, no bias); shares on 5 key classes ----------------
BST = {'on': False, 'lab': None, 'out': {}, 'calls': 0, 'mask': None}
_oatt = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn68(module, query, key, value, attention_mask, **kw):
    if not (BST['on'] and module.layer_idx in FULL): return _oatt(module, query, key, value, attention_mask, **kw)
    li = module.layer_idx; nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk = query.shape[1], key.shape[1]; rep = Hq // Hk
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    causal = torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > nc + i, float('-inf'))
    if BST['mask'] is not None: causal[:, BST['mask'][0]:BST['mask'][1]] = float('-inf')     # smoke: pool inserted but masked
    m = causal[None, None]
    sc_ = kw.get('scaling', getattr(module, 'scaling', None)); BST['calls'] += 1
    lab = BST['lab'][li] if BST['lab'] is not None else None             # (Hk, nc) int8: 0 prefix, 1 detail, 2 recent, 3 coarse, +4 evidence
    if lab is not None:
        out = [[] for _ in range(5)]
        for g in range(Hk):
            s = (query[0, g * rep:(g + 1) * rep, -1].float() @ key[0, g].float().T) * sc_ + m[0, 0, -1].float()[None]
            a = torch.softmax(s, -1)[:, :nc]; lg = lab[g]; t = lg % 4
            for q_, msk in enumerate((t == 1, t == 2, t == 3, (lg >= 4) & (t != 3), lg == 7)): out[q_].append((a * msk).sum(-1))
            del s, a
        BST['out'][li] = tuple(torch.cat(o) for o in out)
    return _sdpa(module, query, key, value, m, dropout=0.0, scaling=sc_, is_causal=False)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn68
@torch.no_grad()
def read(cache, mp, sid, lab=None):
    st = lin_states(cache); orig = kv_of(cache)
    BST.update(on=True, lab=lab, out={}, calls=0)
    try:
        L = len(sid); e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        hn = out.last_hidden_state[0, -1]; lg = lscore(hn).cpu(); assert BST['calls'] == len(FULL), BST['calls']
        sh = {k: [[round(float(t[h]), 5) for h in range(len(t))] for t in v] for k, v in BST['out'].items()}
    finally:
        BST.update(on=False, lab=None); set_kv(cache, orig); set_lin(cache, st)
    return lg, sh
def first_vis(S, k):
    a, b = S['spans'][k]; return a + int((S['ids'][a:b] == VTOK).nonzero()[0])
@torch.no_grad()
def slow_pool(S, CBi, Bc):
    """slow path over the coarse chunks (see module doc). Returns pool dict, per-chunk occupancy list, info."""
    nC = len(S['spans']); P = S['P']; occ = [0] * nC; ks = list(range(0, nC, args.stride))
    if Bc <= 0: return None, occ, dict(nframes=0, stride=args.stride, ntok=0, n_fwd=0)
    Sc = build_gpu(CBi); assert Sc['P'] == P and bool((Sc['ids'][:P] == S['ids'][:P]).all()) and len(Sc['spans']) == len(ks)
    pos = Sc['pos'].clone(); nt = []
    for j, k in enumerate(ks):
        a, b = Sc['spans'][j]; vj = a + int((Sc['ids'][a:b] == VTOK).nonzero()[0]); vm = first_vis(S, k)
        pos[:, :, a:b] += S['pos'][0, 0, vm] - pos[0, 0, vj]; nt.append(int((Sc['ids'][a:b] == VTOK).sum()))
    assert bool((pos[:, :, :P] == S['pos'][:, :, :P]).all()); Sc['pos'] = pos; assert len(set(nt)) == 1, set(nt)
    ntok = nt[0]; Fcap = Bc // ntok; stride = args.stride
    cache = fwd(Sc, 0, P, None); ej = torch.full((P,), -1, dtype=torch.long, device=DEV); ev_ = torch.zeros(P, dtype=torch.bool, device=DEV); et = torch.arange(P, device=DEV)
    frames = []; nf = 0
    for k in range(nC):
        if k % args.stride == 0 and k % stride == 0:
            j = k // args.stride; a, b = Sc['spans'][j]; cache = fwd(Sc, a, b, cache, [j]); Sc['VC'].pop(j, None); nf += 1
            ej = torch.cat([ej, torch.full((b - a,), j, dtype=torch.long, device=DEV)]); ev_ = torch.cat([ev_, Sc['ids'][a:b] == VTOK]); et = torch.cat([et, torch.arange(a, b, device=DEV)]); frames.append(j)
            if len(frames) > Fcap:
                stride *= 2; frames = [jj for jj in frames if ks[jj] % stride == 0]
                kp = (ej == -1) | torch.isin(ej, torch.tensor(frames, device=DEV)); ki = kp.nonzero().squeeze(1)
                for li in FULL:
                    Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, ki]; Lr.values = Lr.values[:, :, ki]
                ej, ev_, et = ej[ki], ev_[ki], et[ki]
            assert cache.layers[FULL[0]].keys.shape[2] == len(ej)
        occ[k] = len(frames) * ntok
    vi = ev_.nonzero().squeeze(1)
    pl = dict(K={li: cache.layers[li].keys[:, :, vi].clone() for li in FULL}, V={li: cache.layers[li].values[:, :, vi].clone() for li in FULL},
              kchunk=[ks[int(x)] for x in ej[vi].tolist()], stride=stride, nframes=len(frames), ntok=ntok, pos=Sc['pos'][:, 0, et[vi]].clone())
    assert len(pl['kchunk']) == occ[-1]
    keep = torch.cat([torch.arange(P, device=DEV), vi]); assert bool((ej[:P] == -1).all())
    for li in FULL:
        Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, keep].contiguous(); Lr.values = Lr.values[:, :, keep].contiguous()
    pl['scache'] = cache
    del Sc; torch.cuda.empty_cache()
    return pl, occ, dict(nframes=len(frames), stride=stride, ntok=ntok, n_fwd=nf)
def subgrid(S, ntok_c, cwh):
    """per main chunk: indices (into the chunk's visual tokens, raster order) of a uniform hc x wc sub-grid."""
    wc, hc = cwh[0] // 32, cwh[1] // 32; assert wc * hc == ntok_c; out = {}
    for k in range(len(S['spans'])):
        g = S['grid'][k]; hm, wm = int(g[1]) // 2, int(g[2]) // 2
        rr = [int(math.floor((i + 0.5) * hm / hc)) for i in range(hc)]; cc = [int(math.floor((j + 0.5) * wm / wc)) for j in range(wc)]
        out[k] = torch.tensor([r * wm + c_ for r in rr for c_ in cc], device=DEV)
    return out
def rot_keys(K, delta):
    """K (1, H, n, D) post-RoPE keys; delta (3, n) position change -> keys at old+delta (float32 math, one bf16 rounding)."""
    cos, sin = lm.rotary_emb(K.float(), delta[:, None, :].to(DEV))
    _, k = apply_rotary_pos_emb(K.float(), K.float(), cos.float(), sin.float()); return k.to(K.dtype)
def nbytes_lin(cache): return int(sum(t.numel() * t.element_size() for i in LIN for t in (cache.layers[i].recurrent_states, cache.layers[i].conv_states)))
def one_video(v, Bc):
    global NKV
    t0 = time.time(); CB = Bc.pop('coarse'); S = gpuS(Bc); nC = len(S['spans']); mp = maxpos(S, nC - 1); P = S['P']; N = S['spans'][-1][1]
    seed = 0 * 100003 + int(SIDX[v]); qs = qof(v)
    if args.smoke: qs = qs[:args.smoke]
    Q = {}
    for i in qs:
        x = QALL[i]; assert len(x['options']) == 4; evk = evchunks(x, nC); evpos = torch.cat([torch.arange(*S['spans'][k], device=DEV) for k in evk])
        Q[i] = dict(sid=suffix(x, post_q), evk=evk, evpos=evpos)
    RES = {i: {} for i in qs}; tim = {}; INFO = {}
    def lab_pool(i, kchunk):
        lc = torch.full((len(kchunk),), 3, dtype=torch.int8, device=DEV)
        lc[torch.isin(torch.tensor(kchunk, device=DEV), torch.tensor(Q[i]['evk'], device=DEV))] += 4; return lc
    def answer(name, cache, tokcell, rs, pool=None, prefix_kv=None):
        """main-stream reading; pool inserted after the prefix (keys as given in pool['K'] or pool['Kx']); prefix_kv replaces prefix keys."""
        C = tokcell.shape[0]; lb0 = torch.zeros(N, dtype=torch.int8, device=DEV); lb0[P:rs] = 1; lb0[rs:] = 2
        orig = kv_of(cache); npl = 0
        if pool is not None:
            npl = len(pool['kchunk']); KK = pool.get('Kuse', pool['K'])
            set_kv(cache, {li: (torch.cat([orig[li][0][:, :, :P] if prefix_kv is None else prefix_kv[li], KK[li], orig[li][0][:, :, P:]], 2),
                                torch.cat([orig[li][1][:, :, :P], pool['V'][li], orig[li][1][:, :, P:]], 2)) for li in FULL})
        try:
            for i in qs:
                lb = lb0.clone(); lb[Q[i]['evpos']] += 4; L_ = lb[tokcell]
                if npl: L_ = torch.cat([L_[:, :P], lab_pool(i, pool['kchunk'])[None].expand(C, -1), L_[:, P:]], 1)
                lg, sh = read(cache, mp, Q[i]['sid'], lab={li: L_[j * NKV:(j + 1) * NKV] for j, li in enumerate(FULL)})
                RES[i][name] = dict(lg=R4(lg), sh=sh, npool=npl)
        finally:
            set_kv(cache, orig)
        torch.cuda.empty_cache()
    def answer_slow(name, pool):
        sc = pool['scache']; C = len(FULL) * NKV
        for i in qs:
            L_ = torch.cat([torch.zeros(P, dtype=torch.int8, device=DEV), lab_pool(i, pool['kchunk'])])[None].expand(C, -1)
            lg, sh = read(sc, mp, Q[i]['sid'], lab={li: L_[j * NKV:(j + 1) * NKV] for j, li in enumerate(FULL)})
            RES[i][name] = dict(lg=R4(lg), sh=sh, npool=len(pool['kchunk']))
    # ---- Q0: prefix + question
    cq = fwd(S, 0, P, None); NKV = cq.layers[FULL[0]].keys.shape[1]
    for i in qs:
        lg, sh = read(cq, P - 1, Q[i]['sid'], lab={li: torch.zeros(NKV, P, dtype=torch.int8, device=DEV) for li in FULL})
        RES[i]['Q0'] = dict(lg=R4(lg), sh=sh, npool=0)
    del cq
    # ---- slow passes, P1 / P2
    t1 = time.time(); p_own, occ_own, INFO['own'] = slow_pool(S, CB['own'], args.bc); tim['slow_own'] = round(time.time() - t1, 1)
    t1 = time.time(); p_oth, occ_oth, INFO['oth'] = slow_pool(S, CB['oth'], args.bc); tim['slow_oth'] = round(time.time() - t1, 1)
    assert occ_own == occ_oth
    INFO['oth']['src'] = CB['oth']['src']; INFO['oth']['src_nC'] = CB['oth']['src_nC']; INFO['cwh'] = Bc['cwh']
    answer_slow('P1', p_own); answer_slow('P2', p_oth)
    BY = dict(kv_entry=int(sum(2 * p_own['K'][li][0, :, 0].numel() * p_own['K'][li].element_size() for li in FULL)), slow_lin=nbytes_lin(p_own['scache']))
    del p_oth['scache'], p_oth; p_own.pop('scache'); torch.cuda.empty_cache(); print('  ', v, 'slow', INFO, tim, flush=True)
    # ---- S1
    t1 = time.time(); cA, meta, VCc, n1, nr1 = stream_A(S, seed); tim['S1_stream'] = round(time.time() - t1, 1)
    C = len(FULL) * NKV; tokA = meta['tok']; kind = meta['kind']
    rec = tokA[kind == 2]; rs = int(rec.min()); assert bool((rec == torch.arange(rs, N, device=DEV)).all())
    answer('S1', cA, tokA[None].expand(C, -1), rs); nA = len(tokA); del cA; torch.cuda.empty_cache()
    CST = {}
    def run(name, occ=None):
        t1 = time.time(); cc, st, _ = stream_cells68(S, seed, VCc, n1, nr1, v, occ=occ); tim[f'{name}_stream'] = round(time.time() - t1, 1)
        tk = st.pop('tok'); CST[name] = dict(st, n_entries_end=int(tk.shape[1]), short_end=int(nA - tk.shape[1] - st['occ_end'])); return cc, tk
    # ---- C0
    cc, tk = run('C0'); answer('C0', cc, tk, rs); BY['main_lin'] = nbytes_lin(cc); BY['C0_entries'] = int(tk.shape[1]); del cc, tk; torch.cuda.empty_cache()
    # ---- C1 stream: D6 / C1 / X1 (+ smoke X1z)
    cc, tk = run('C1', occ=occ_own); BY['C1_detail_entries'] = int(tk.shape[1]); BY['pool_entries'] = len(p_own['kchunk'])
    answer('D6', cc, tk, rs); answer('C1', cc, tk, rs, pool=p_own)
    wc, hc = Bc['cwh'][0] // 32, Bc['cwh'][1] // 32; Gs = max(wc, hc); nf = p_own['nframes']; nt = p_own['ntok']; Lc = nf * Gs
    f_ = torch.arange(nf * nt, device=DEV) // nt; w_ = torch.arange(nf * nt, device=DEV) % nt; st_ = P - Lc + f_ * Gs
    newpos = torch.stack([st_, st_ + w_ // wc, st_ + w_ % wc]); dpool = newpos - p_own['pos']
    orig = kv_of(cc); dpre = torch.full((3, P), -Lc, dtype=torch.long, device=DEV)
    if args.smoke:
        p_own['Kuse'] = {li: rot_keys(p_own['K'][li], torch.zeros_like(dpool)) for li in FULL}
        answer('X1z', cc, tk, rs, pool=p_own, prefix_kv={li: rot_keys(orig[li][0][:, :, :P], torch.zeros_like(dpre)) for li in FULL})
        rt = max(float((rot_keys(rot_keys(p_own['K'][li], dpool), -dpool).float() - p_own['K'][li].float()).abs().max() / p_own['K'][li].float().abs().max()) for li in FULL)
        print('SMOKE rotation round trip max rel err %.5f' % rt, flush=True)
    p_own['Kuse'] = {li: rot_keys(p_own['K'][li], dpool) for li in FULL}
    answer('X1', cc, tk, rs, pool=p_own, prefix_kv={li: rot_keys(orig[li][0][:, :, :P], dpre) for li in FULL})
    INFO['X1'] = dict(Lc=Lc, G=Gs, block=[P - Lc, P - 1], prefix_shift=-Lc)
    del cc, tk, orig, p_own; torch.cuda.empty_cache()
    rows = []
    for i in qs:
        x = QALL[i]
        if args.smoke:
            print('SMOKE q', i, 'X1z vs C1 max|dlg| %.4f' % float((torch.tensor(RES[i]['X1z']['lg']) - torch.tensor(RES[i]['C1']['lg'])).abs().max()), flush=True)
        rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], nC=nC, evk=[Q[i]['evk'][0], Q[i]['evk'][-1]], R=RES[i]))
    vrow = dict(kind='video', video=v, nC=nC, P=P, N=N, rs=rs, nA_end=nA, info=INFO, bytes=BY, cell_stream=CST, sec=tim, sec_total=round(time.time() - t0, 1),
                gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), smoke=args.smoke, share_order=['detail', 'recent', 'coarse', 'ev_fine', 'ev_coarse'])
    f = f'{OD}/v/{v}.jsonl'
    with open(f + '.tmp', 'w') as fo:
        for r_ in rows: fo.write(json.dumps(r_) + '\n')
        fo.write(json.dumps(vrow) + '\n')
    os.replace(f + '.tmp', f)
    print(v, 'chunks', nC, 'times', tim, 'cells', CST, 'bytes', BY, 'GB', vrow['gb_peak'], flush=True)
    del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
from concurrent.futures import ThreadPoolExecutor
todo = [v for v in vids if not os.path.exists(f'{OD}/v/{v}.jsonl')]
EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(cpu_full, todo[0])} if todo else {}
for j, v in enumerate(todo):
    Bc = fut.pop(v).result()
    if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(cpu_full, todo[j + 1])
    one_video(v, Bc); del Bc
print('ALL_DONE', flush=True)
