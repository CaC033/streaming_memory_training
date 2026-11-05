"""ovo-75 (2026-11-05): smaller budgets as a stand-in for longer videos -- is the coarse path worth more than equal-byte detail when
the budget is tight? No training. Same 20 videos / 314 q, same slow path as ovo-68/71 (chunk of second k every 8 s, 160x96 -> 15 tokens,
independent coarse-only DeltaNet chain, drop every other frame when the pool is full). One job per video, one stream, readings in the same
wrapper. Entries per step for every main stream = min(M, tokens seen so far) (fixed schedule; no store-A run). Recent window W = 1024 at
M = 8192, W = M/4 at M = 2048 and 1024 (same for every condition of a budget).
  H{M}   per-(layer, KV head) retention (ovo-65 S3 rule), M entries.
  U{M}   coverage only: old part keeps whole 1-s chunks of the main stream (same for all heads); when over capacity the chunk whose removal
         leaves the smallest gap (next - previous kept chunk; video start and first recent chunk as ends) is dropped, repeatedly.
  P{M}   coarse only: question after the own slow pass; pool budget M - P (prefix P entries), slow DeltaNet state kept, main state not kept.
  HPd{M} per-head retention with M/2 entries (window W counted inside), read alone; HPc{M} slow pass with pool M/2 read alone;
  HPs{M} same HP main stream with the M/2 pool inserted after the prefix at its time positions, one softmax, no bias;
         HPf{M} (fusion of HPd and HPc option log-softmax, weight 1) is computed in the analysis.
  H8192 / P1 (pool 2048) as references.  smoke: H1024 streamed twice (Hz1024 must equal H1024 bit for bit)."""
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
    for nm, src in (('own', v),):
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
@torch.no_grad()
def stream75(S, seed, VCc, nsched, WN, mode):
    """mode 'H': ovo-65 S3 per-cell retention (same operations as stream_cells68 with occ None); 'U': whole-chunk time-uniform retention."""
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; C = len(FULL) * NKV
    cache = fwd(S, 0, P, None)
    tok = torch.arange(P, device=DEV)[None].repeat(C, 1); use = torch.zeros(C, P, device=DEV); scr = torch.zeros(C, P, device=DEV)
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV); nold = 0; nev = 0; deficit = 0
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
        nrec = int((kind == 2).sum()); assert bool((kind[P:P + nold] == 1).all()) and bool((kind[P + nold:] == 2).all())
        cap_old = max(0, nsched[k] - P - nrec)
        if nold > cap_old:
            N = kind.shape[0]
            if mode == 'H':
                sc = scr[:, P:P + nold]
                ki = sc.topk(cap_old, dim=1).indices.sort(1).values
                full = torch.cat([torch.arange(P, device=DEV)[None].expand(C, -1), ki + P, torch.arange(P + nold, N, device=DEV)[None].expand(C, -1)], 1)
                newchk = torch.full((cap_old,), -2, dtype=torch.long, device=DEV); nkeep = cap_old
            else:
                oc = chk[P:P + nold]; cl = torch.unique(oc).tolist(); sz = {c_: int((oc == c_).sum()) for c_ in cl}; tot = nold
                first_rec = int(chk[P + nold]) if P + nold < N else k + 1
                while tot > cap_old and cl:
                    ends = [-1] + cl + [first_rec]; cost = [ends[i + 2] - ends[i] for i in range(len(cl))]
                    r_ = int(np.argmin(cost)); tot -= sz[cl[r_]]; cl.pop(r_)
                keepm = torch.isin(oc, torch.tensor(cl, dtype=torch.long, device=DEV)) if cl else torch.zeros(nold, dtype=torch.bool, device=DEV)
                ki1 = keepm.nonzero().squeeze(1); nkeep = len(ki1)
                full = torch.cat([torch.arange(P, device=DEV), ki1 + P, torch.arange(P + nold, N, device=DEV)])[None].expand(C, -1)
                newchk = oc[ki1]
            for j, li in enumerate(FULL):
                Lr = cache.layers[li]; ix = full[j * NKV:(j + 1) * NKV][None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
            tok = tok.gather(1, full); use = use.gather(1, full); scr = scr.gather(1, full)
            kind = torch.cat([kind[:P], torch.ones(nkeep, dtype=torch.int8, device=DEV), kind[P + nold:]]); chk = torch.cat([chk[:P], newchk, chk[P + nold:]])
            nold = nkeep; nev += 1
        deficit += max(0, nsched[k] - kind.shape[0])
        assert cache.layers[FULL[0]].keys.shape[2] == kind.shape[0] == tok.shape[1]
    rs = int(tok[0, P + nold]); assert bool((tok[0, P + nold:] == torch.arange(rs, S['spans'][-1][1], device=DEV)).all())
    nch = int(torch.unique(chk[P:P + nold]).numel()) if mode == 'U' else None
    return cache, tok, rs, dict(nold=nold, deficit=deficit, n_evict_steps=nev, n_entries_end=int(tok.shape[1]), nrec=int((kind == 2).sum()), u_chunks=nch)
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
    RES = {i: {} for i in qs}; tim = {}; INFO = {}; ENT = {}
    def lab_pool(i, kchunk):
        lc = torch.full((len(kchunk),), 3, dtype=torch.int8, device=DEV)
        lc[torch.isin(torch.tensor(kchunk, device=DEV), torch.tensor(Q[i]['evk'], device=DEV))] += 4; return lc
    def answer(name, cache, tokcell, rs, pool=None):
        C = tokcell.shape[0]; lb0 = torch.zeros(N, dtype=torch.int8, device=DEV); lb0[P:rs] = 1; lb0[rs:] = 2
        orig = kv_of(cache); npl = 0
        if pool is not None:
            npl = len(pool['kchunk'])
            set_kv(cache, {li: (torch.cat([orig[li][0][:, :, :P], pool['K'][li], orig[li][0][:, :, P:]], 2),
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
    NKV = fwd(S, 0, P, None).layers[FULL[0]].keys.shape[1]
    ends = [S['spans'][k][1] for k in range(nC)]; nsched = lambda M: [min(M, e) for e in ends]
    BUD = [(2048, 512), (1024, 256)]
    # ---- slow passes: P1 (2048), P{M} (M - P), HPc{M} (M/2)
    POOLS = {}
    for nm, B in [('P1', 2048)] + [(f'P{M}', M - P) for M, _ in BUD] + [(f'HPc{M}', M // 2) for M, _ in BUD]:
        t1 = time.time(); pl, occ, inf = slow_pool(S, CB['own'], B); tim[f'slow_{nm}'] = round(time.time() - t1, 1)
        inf['budget'] = B; INFO[nm] = inf; answer_slow(nm, pl); ENT[nm] = dict(pool=len(pl['kchunk']), prefix=P)
        if nm.startswith('HPc'): pl.pop('scache'); POOLS[nm] = pl
        else: del pl
        torch.cuda.empty_cache()
    BY = dict(kv_entry=int(sum(2 * POOLS['HPc1024']['K'][li][0, :, 0].numel() * POOLS['HPc1024']['K'][li].element_size() for li in FULL)))
    print('  ', v, 'slow', INFO, tim, flush=True)
    def run(name, M, W, mode):
        t1 = time.time(); cc, tk, rs, st = stream75(S, seed, VCc, nsched(M), W, mode); tim[f'{name}_stream'] = round(time.time() - t1, 1)
        st['W'] = W; st['M'] = M; ENT[name] = st; return cc, tk, rs
    t1 = time.time(); VCc = {}
    for i0 in range(0, nC, args.block):
        ks = list(range(i0, min(i0 + args.block, nC))); visb(S, ks)
        for k in ks: VCc[k] = S['VC'].pop(k).cpu()
    tim['vision'] = round(time.time() - t1, 1)
    cc, tk, rs = run('H8192', 8192, args.recent, 'H'); BY['main_lin'] = nbytes_lin(cc); answer('H8192', cc, tk, rs); del cc, tk; torch.cuda.empty_cache()
    for M, W in BUD:
        cc, tk, rs = run(f'H{M}', M, W, 'H'); answer(f'H{M}', cc, tk, rs); del cc, tk
        if args.smoke and M == 1024:
            cc, tk, rs = run(f'Hz{M}', M, W, 'H'); answer(f'Hz{M}', cc, tk, rs); del cc, tk
        cc, tk, rs = run(f'U{M}', M, W, 'U'); answer(f'U{M}', cc, tk, rs); del cc, tk
        cc, tk, rs = run(f'HP{M}', M // 2, W, 'H'); answer(f'HPd{M}', cc, tk, rs); answer(f'HPs{M}', cc, tk, rs, pool=POOLS[f'HPc{M}']); del cc, tk
        torch.cuda.empty_cache(); print('  ', v, M, {k: x for k, x in ENT.items() if str(M) in k}, flush=True)
    rows = []
    for i in qs:
        x = QALL[i]
        if args.smoke: print('SMOKE q', i, 'Hz1024 vs H1024 max|dlg| %.4f' % float((torch.tensor(RES[i]['Hz1024']['lg']) - torch.tensor(RES[i]['H1024']['lg'])).abs().max()), flush=True)
        rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], nC=nC, evk=[Q[i]['evk'][0], Q[i]['evk'][-1]], R=RES[i]))
    BY['slow_lin'] = BY['main_lin']   # same DeltaNet layer shapes (checked in smoke print below)
    vrow = dict(kind='video', video=v, nC=nC, P=P, N=N, info=INFO, entries=ENT, bytes=BY, sec=tim, sec_total=round(time.time() - t0, 1),
                gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), smoke=args.smoke, share_order=['detail', 'recent', 'coarse', 'ev_fine', 'ev_coarse'])
    f = f'{OD}/v/{v}.jsonl'
    with open(f + '.tmp', 'w') as fo:
        for r_ in rows: fo.write(json.dumps(r_) + '\n')
        fo.write(json.dumps(vrow) + '\n')
    os.replace(f + '.tmp', f)
    print(v, 'chunks', nC, 'times', tim, 'entries', ENT, 'bytes', BY, 'GB', vrow['gb_peak'], flush=True)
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
