"""ovo-65 (2026-11-04), ideation round 17 card 3, true streaming version of ovo-56 (per-(layer, KV head) retention). No training.
Per video, in one job, same video stream, same vision features, same reading path (one SDPA wrapper, keys of every KV head in position order):
  S1  store A as is (= m56.stream_A / mech51.stream_A: M 8192, recent 1024, nq 128, ovo-04 per-video seed, grouping at tau 0.7).
      The number of cache entries after every chunk is recorded (n1[k]); S2-S4 keep exactly that many entries per (layer, KV head) cell.
  F   full KV, block prefill (48 chunks), same vision features.
  S2  one shared set for all 32 cells: old candidates ranked by the sum of the 32 cells' later-use, no grouping (= ovo-56 'topsum', streamed).
  S3  per cell: each (layer, KV head) keeps its own old tokens, ranked by its own later-use (4 query heads summed, accumulated while the token
      is in the recent window, frozen when it leaves). Softmax denominators are the cell's own store; later layers see the K/V written after
      earlier layers read their own stores (real streaming); DeltaNet states update as usual.
  S4  per cell uniform random retention: each (cell, token) gets an iid U(0,1) priority when it leaves the recent window; keep the top
      (streaming reservoir by random priority); generator seeded by crc32(video|S4).
All of S2-S4: prefix and recent window are kept in every cell (identical to S1's recent-window rule); old candidates are all tokens of chunks
that left the recent window (visual and text tokens, as ovo-56); after every chunk old capacity = n1[k] - P - n_recent, so entries per cell
equal S1's entries at every step. Query sampling for the later-use score uses the same seed as S1 (same sampled positions per chunk).
Per question and reading: option scores, cosine distance to F of the 8 full-attention layer outputs, of the 32 block outputs and of the
final normed hidden state at the last question token; attention share of the last query on evidence / old / recent keys; evidence coverage.
Smoke extras: S3 with unlimited cells (no eviction) vs F; S1 vs ovo-56 A_stream (lead compares offline)."""
import os, sys, json, time, math, argparse, random, zlib
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--videos', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--M', type=int, default=8192); ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--nq', type=int, default=128); ap.add_argument('--seed_index', default='r47_seed_index.json')
ap.add_argument('--modes', default='S2,S3,S4'); ap.add_argument('--inf_check', type=int, default=0)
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
MODES = [m for m in args.modes.split(',') if m]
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
def stream_cells(S, mode, seed, VCc, n1, nr1, v):
    """S2 / S3 / S4 (see module doc). n1 None = unlimited cells (smoke check). Returns cache, per-cell token ids (C, N) and stats."""
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; WN = args.recent; C = len(FULL) * NKV
    gen = torch.Generator(device=DEV).manual_seed(zlib.crc32(f'{v}|S4'.encode()))
    cache = fwd(S, 0, P, None)
    tok = torch.arange(P, device=DEV)[None].repeat(C, 1); use = torch.zeros(C, P, device=DEV); scr = torch.zeros(C, P, device=DEV)
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV); nold = 0
    deficit = 0; nev = 0; mism_rec = 0
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        tok = torch.cat([tok, torch.arange(a, b, device=DEV)[None].expand(C, -1)], 1)
        use = torch.cat([use, torch.zeros(C, L, device=DEV)], 1); scr = torch.cat([scr, torch.zeros(C, L, device=DEV)], 1)
        kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        H = CAP['H']; mrec = (kind == 2) & (chk != k); nm_ = int(mrec.sum())
        for j, li in enumerate(FULL):
            a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys)        # (Hq, nq, N) over each cell's own keys
            if nm_: use[j * NKV:(j + 1) * NKV, mrec] += a_[:, :, mrec].sum(1).view(NKV, -1, nm_).sum(1)
            del a_
        while True:   # same recent-window rule as S1
            rec = kind == 2; rchunks = torch.unique(chk[rec])
            if int(rec.sum()) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); m = rec & (chk == kk); kind[m] = 1; nf = int(m.sum())
            if mode == 'S3': scr[:, m] = use[:, m]
            elif mode == 'S2': scr[:, m] = use[:, m].sum(0, keepdim=True).expand(C, -1)
            elif mode == 'S4': scr[:, m] = torch.rand(C, nf, generator=gen, device=DEV)
            else: raise ValueError(mode)
            nold += nf
        nrec = int((kind == 2).sum()); assert bool((kind[P:P + nold] == 1).all()) and bool((kind[P + nold:] == 2).all())
        if n1 is not None:
            mism_rec += int(nrec != nr1[k]); cap_old = max(0, n1[k] - P - nrec)
            if nold > cap_old:
                sc = scr[:, P:P + nold]
                if mode == 'S2': ki = sc[0].topk(cap_old).indices.sort().values[None].expand(C, -1)
                else: ki = sc.topk(cap_old, dim=1).indices.sort(1).values
                N = kind.shape[0]
                full = torch.cat([torch.arange(P, device=DEV)[None].expand(C, -1), ki + P, torch.arange(P + nold, N, device=DEV)[None].expand(C, -1)], 1)
                for j, li in enumerate(FULL):
                    Lr = cache.layers[li]; ix = full[j * NKV:(j + 1) * NKV][None, :, :, None]
                    Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
                tok = tok.gather(1, full); use = use.gather(1, full); scr = scr.gather(1, full)
                kind = torch.cat([kind[:P], torch.ones(cap_old, dtype=torch.int8, device=DEV), kind[P + nold:]]); chk = torch.cat([chk[:P], torch.full((cap_old,), -2, dtype=torch.long, device=DEV), chk[P + nold:]])
                nold = cap_old; nev += 1
            deficit += max(0, n1[k] - kind.shape[0])
        assert cache.layers[FULL[0]].keys.shape[2] == kind.shape[0] == tok.shape[1]
    o = tok[:, P:P + nold]; assert bool((o[:, 1:] > o[:, :-1]).all()) if nold > 1 else True
    return cache, dict(tok=tok, kind=kind, nold=nold, deficit=deficit, n_evict_steps=nev, recent_mismatch=mism_rec)
@torch.no_grad()
def prefill_F(S, VCc):
    P = S['P']; cache = fwd(S, 0, P, None); sp = S['spans']; n = len(sp)
    for i in range(0, n, args.block):
        ks = list(range(i, min(i + args.block, n)))
        for k in ks: S['VC'][k] = VCc[k].to(DEV)
        cache = fwd(S, sp[ks[0]][0], sp[ks[-1]][1], cache, ks)
        for k in ks: S['VC'].pop(k, None)
    assert cache.layers[FULL[0]].keys.shape[2] == sp[-1][1]
    return cache
def cpu_full(v):
    V = Vid(v, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return Bc
def gpuS(Bc):
    S = build_gpu(Bc); S['ks'] = Bc['ks']; return S
pre_q, post_q = qprefix()
# ---------------- one SDPA wrapper for every reading (as m56.attn56, no bias) ----------------
BST = {'on': False, 'lab': None, 'out': {}, 'calls': 0}
_oatt = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn65(module, query, key, value, attention_mask, **kw):
    if not (BST['on'] and module.layer_idx in FULL): return _oatt(module, query, key, value, attention_mask, **kw)
    li = module.layer_idx; nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk = query.shape[1], key.shape[1]; rep = Hq // Hk
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    causal = torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > nc + i, float('-inf')); m = causal[None, None]
    sc_ = kw.get('scaling', getattr(module, 'scaling', None)); BST['calls'] += 1
    lab = BST['lab'][li] if BST['lab'] is not None else None             # (Hk, nc) int8: 0 prefix, 1 old, 2 recent, +4 evidence chunk
    if lab is not None:
        ev, old, rc = [], [], []
        for g in range(Hk):
            s = (query[0, g * rep:(g + 1) * rep, -1].float() @ key[0, g].float().T) * sc_ + m[0, 0, -1].float()[None]
            a = torch.softmax(s, -1)[:, :nc]; lg = lab[g]
            ev.append((a * (lg >= 4)).sum(-1)); old.append((a * ((lg % 4) == 1)).sum(-1)); rc.append((a * ((lg % 4) == 2)).sum(-1)); del s, a
        BST['out'][li] = (torch.cat(ev), torch.cat(old), torch.cat(rc))
    return _sdpa(module, query, key, value, m, dropout=0.0, scaling=sc_, is_causal=False)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn65
@torch.no_grad()
def read(cache, mp, sid, lab=None):
    """answer pass; returns option scores, attention shares, last-token vectors (8 attention outputs, 32 block outputs, final normed)."""
    st = lin_states(cache); orig = kv_of(cache)
    BST.update(on=True, lab=lab, out={}, calls=0); ST['cap'] = {}
    try:
        L = len(sid); e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        hn = out.last_hidden_state[0, -1]; lg = lscore(hn).cpu(); assert BST['calls'] == len(FULL), BST['calls']
        Cp = ST['cap']
        vec = dict(attn=torch.stack([Cp[('attn', li)][-1] for li in FULL]).float().cpu(), block=torch.stack([Cp[('block', i)][-1] for i in range(NL)]).float().cpu(), fin=hn.float().cpu())
        sh = {k: [[round(float(t[h]), 5) for h in range(len(t))] for t in v] for k, v in BST['out'].items()}
    finally:
        BST.update(on=False, lab=None); ST['cap'] = None; set_kv(cache, orig); set_lin(cache, st)
    return lg, sh, vec
def cosd(a, b): return R4(1 - Fn.cosine_similarity(a, b, dim=-1))
def one_video(v, Bc):
    t0 = time.time(); S = gpuS(Bc); nC = len(S['spans']); mp = maxpos(S, nC - 1); P = S['P']; N = S['spans'][-1][1]
    seed = 0 * 100003 + int(SIDX[v]); qs = qof(v)
    if args.smoke: qs = qs[:args.smoke]
    kidv = kid_of(S); labbase = None; Q = {}
    for i in qs:
        x = QALL[i]; assert len(x['options']) == 4; evk = evchunks(x, nC); evpos = torch.cat([torch.arange(*S['spans'][k], device=DEV) for k in evk])
        Q[i] = dict(sid=suffix(x, post_q), evk=evk, evpos=evpos)
    RES = {i: {} for i in qs}; VEC = {i: {} for i in qs}; VST = {}; tim = {}
    def answer(name, cache, tokcell, rs):
        """tokcell: (C, Ncache) token id per cache entry per cell; rs: first recent token id."""
        lb0 = torch.zeros(N, dtype=torch.int8, device=DEV); lb0[P:rs] = 1; lb0[rs:] = 2
        for i in qs:
            lb = lb0.clone(); lb[Q[i]['evpos']] += 4; L_ = lb[tokcell]
            lg, sh, vec = read(cache, mp, Q[i]['sid'], lab={li: L_[j * NKV:(j + 1) * NKV] for j, li in enumerate(FULL)})
            RES[i][name] = dict(lg=R4(lg), sh=sh); VEC[i][name] = vec
        torch.cuda.empty_cache()
    def cov_stats(name, tokcell, rs):
        """retention structure of the old part (tokens P..rs-1) over the 32 cells; per-question evidence coverage."""
        Nold = rs - P; C = tokcell.shape[0]; B = torch.zeros(C, Nold, dtype=torch.bool, device=DEV)
        o = tokcell[(tokcell >= P) & (tokcell < rs)].view(C, -1); B.scatter_(1, o - P, True)
        cov = B.any(0); kk = B.sum(0)[cov].float(); Bf = B.float(); I = Bf @ Bf.T; n = Bf.sum(1); J = I / (n[:, None] + n[None] - I).clamp_min(1)
        lay = torch.arange(C, device=DEV) // NKV; off = ~torch.eye(C, dtype=torch.bool, device=DEV)
        istxt = (S['ids'][P:rs] != VTOK)
        VST[name] = dict(n_old_per_cell=int(o.shape[1]), cover=round(float(cov.float().mean()), 5), k_mean=round(float(kk.mean()), 3),
                         jac_within_layer=round(float(J[(lay[:, None] == lay[None]) & off].mean()), 4), jac_across_layers=round(float(J[lay[:, None] != lay[None]].mean()), 4),
                         text_frac_kept=round(float((B & istxt[None]).sum() / B.sum()), 4), text_frac_all=round(float(istxt.float().mean()), 4))
        for i in qs:
            ep = Q[i]['evpos']; eo = ep[ep < rs]
            if len(eo) == 0: RES[i].setdefault('cov', {})[name] = None; continue
            Be = B[:, eo - P]
            RES[i].setdefault('cov', {})[name] = dict(n_ev_old=len(eo), ev_tok_any=round(float(Be.any(0).float().mean()), 4), ev_frac_per_cell=round(float(Be.float().mean()), 4),
                                                       cells_with_ev=int(Be.any(1).sum()), ev_cells_per_layer=[int(Be[j * NKV:(j + 1) * NKV].any(1).sum()) for j in range(len(FULL))],
                                                       ev_chunks_any=round(float(torch.unique(kidv[eo[Be.any(0)]]).numel() / torch.unique(kidv[eo]).numel()), 4))
        del B, Bf, I, J
    # ---- S1: store A as is
    t1 = time.time(); cA, meta, VCc, n1, nr1 = stream_A(S, seed); tim['S1_stream'] = round(time.time() - t1, 1)
    C = len(FULL) * NKV; tokA = meta['tok']; kind = meta['kind']; assert bool((tokA[1:] > tokA[:-1]).all())
    rec = tokA[kind == 2]; rs = int(rec.min()); assert bool((rec == torch.arange(rs, N, device=DEV)).all())
    t1 = time.time(); answer('S1', cA, tokA[None].expand(C, -1), rs); cov_stats('S1', tokA[None].expand(C, -1), rs); tim['S1_answer'] = round(time.time() - t1, 1)
    nA = len(tokA); del cA; torch.cuda.empty_cache(); print('  ', v, 'S1', tim, flush=True)
    # ---- F: full KV
    t1 = time.time(); cF = prefill_F(S, VCc); tim['F_prefill'] = round(time.time() - t1, 1)
    t1 = time.time(); answer('F', cF, torch.arange(N, device=DEV)[None].expand(NKV * len(FULL), -1), rs); tim['F_answer'] = round(time.time() - t1, 1)
    gbF = round(torch.cuda.max_memory_allocated() / 1e9, 1); del cF; torch.cuda.empty_cache()
    # ---- S2 / S3 / S4 (and smoke: S3 unlimited)
    CST = {}
    todo = [(m, m, n1) for m in MODES] + ([('S3', 'S3inf', None)] if args.inf_check else [])
    for mode, name, nn_ in todo:
        t1 = time.time(); cc, st = stream_cells(S, mode, seed, VCc, nn_, nr1, v); tim[f'{name}_stream'] = round(time.time() - t1, 1)
        tk = st.pop('tok'); st.pop('kind'); assert tk.shape[1] == (nA if nn_ is not None else N), (tk.shape, nA)
        t1 = time.time(); answer(name, cc, tk, rs); cov_stats(name, tk, rs); tim[f'{name}_answer'] = round(time.time() - t1, 1)
        CST[name] = dict(st, n_entries_end=int(tk.shape[1])); del cc, tk; torch.cuda.empty_cache()
        print('  ', v, name, 'stream s', tim[f'{name}_stream'], 'answer s', tim[f'{name}_answer'], CST[name], flush=True)
    # ---- rows
    rows = []
    for i in qs:
        x = QALL[i]; dist = {}
        for nm in RES[i]:
            if nm in ('F', 'cov'): continue
            a, f = VEC[i][nm], VEC[i]['F']
            dist[nm] = dict(attn=cosd(a['attn'], f['attn']), block=cosd(a['block'], f['block']), fin=round(float(1 - Fn.cosine_similarity(a['fin'], f['fin'], dim=0)), 5))
        if args.smoke:
            for nm in RES[i]:
                if nm in ('F', 'cov'): continue
                print('SMOKE q', i, nm, 'max|dlg| vs F %.4f' % float((torch.tensor(RES[i][nm]['lg']) - torch.tensor(RES[i]['F']['lg'])).abs().max()), 'fin cosd %.5f' % dist[nm]['fin'], flush=True)
        rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], nC=nC, evk=[Q[i]['evk'][0], Q[i]['evk'][-1]], n_ev=len(Q[i]['evpos']),
                         ev_in_recent=int((Q[i]['evpos'] >= rs).sum()), cov=RES[i].pop('cov'), R=RES[i], dist=dist))
    vrow = dict(kind='video', video=v, nC=nC, P=P, N=N, rs=rs, nA_end=nA, nrec_end=len(rec), n1_min_after_sat=int(min(n1[len(n1) // 2:])), n1_max=int(max(n1)),
                stats=VST, cell_stream=CST, sec=tim, gb_peak_F=gbF, sec_total=round(time.time() - t0, 1), smoke=args.smoke)
    f = f'{OD}/v/{v}.jsonl'
    with open(f + '.tmp', 'w') as fo:
        for r_ in rows: fo.write(json.dumps(r_) + '\n')
        fo.write(json.dumps(vrow) + '\n')
    os.replace(f + '.tmp', f)
    print(v, 'chunks', nC, 'times', tim, 'GB F', gbF, 'cells', CST, flush=True)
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
