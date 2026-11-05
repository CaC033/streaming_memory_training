"""ovo-56 / ovo-57 (2026-11-04), ideation round 17 cards 3 and 4, no training.
Per video (all LVBench questions are at video end):
  A  store A stream = mech51.stream_A (ovo_stream6 store branch: M 8192, recent 1024, nq 128, ovo-04 per-video seed), plus a per-(layer, KV head)
     later-use accumulator over absolute token positions (same attention as A's score, the 4 query heads of each KV head summed; A's own
     score is computed with the identical expression, so the A stream is unchanged).
  F  full KV, block prefill (mech51.prefill_F).
Readings are masks on F: every reading (including full KV and the real A cache) runs through one SDPA wrapper on the 8 full-attention
layers; the cached keys of each KV head are gathered (sorted by position), with an optional additive per-key bias (-inf = padding).
All readings keep the text prefix and A's recent window (the last <=1024 tokens) in every head; only the old part differs. Old budget K =
A's old entries at video end, per (layer, KV head) cell, so every reading has the same number of cells (K x 32) as A.
ovo-56 (card 3): A_mask (A's set in all heads), topsum (top-K of A's summed later-use, no grouping, all heads), head_self (each cell its
  own top-K by its own later-use), head_shuf1/2 (head_self with old token identities relabelled by one random bijection: same overlap
  structure, same bytes), head_rand (each cell K uniform random tokens), head_global (top 32K over all (cell, token) scores; unequal cells),
  head_self_evswap (head_self, cells' evidence-chunk tokens replaced by the same-offset tokens of a same-length other span of the same video
  (mech51 rand0), keys re-rotated to the evidence positions).
ovo-57 (card 4): priority sampling w = (later-use + eps)^gamma, priority w/u, keep top K, tau = (K+1)-th priority, bias log max(1, tau/w);
  per seed: ps05_w, ps05_nw, ps05_shuf (bias permuted among kept), ps0_w (gamma 0, constant bias), ps0_nw.
Also F, A_stream (A's own cache). Per reading: option scores, attention share of the last query on evidence / old / recent keys."""
import os, sys, json, time, math, argparse, random
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--videos', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--M', type=int, default=8192); ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--nq', type=int, default=128); ap.add_argument('--seed_index', default='r47_seed_index.json')
ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--eps', type=float, default=0.01)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m38lib import *
import torch, numpy as np, torch.nn.functional as Fn, zlib
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward as _sdpa
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as _rope
OUT = os.path.abspath(args.out); OD = os.path.dirname(OUT); NPZ = f'{OD}/npz'; os.makedirs(NPZ, exist_ok=True)
SEL = json.load(open(args.qsel)); VALL = SEL['videos']; SIDX = json.load(open(args.seed_index))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
if args.videos: vids = args.videos.split(',')
elif args.smoke: vids = [sorted(VALL, key=lambda v: need[v])[0]]
else: vids = assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
DONE = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try:
            r = json.loads(l)
            if r.get('kind') == 'q': DONE.add(r['id'])
        except Exception: pass
fo = open(OUT, 'a')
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
def randspans(x, evk, nC, nd=2):
    n = len(evk); rg = random.Random(int(x['id']) * 7919 + 1)
    ok = [s for s in range(0, nC - n - 15) if s + n <= evk[0] - 30 or s >= evk[-1] + 31]
    if len(ok) < nd: ok = [s for s in range(0, nC - n - 15) if s + n <= evk[0] or s > evk[-1]]   # long evidence (not in the ovo-51 set): relax the gap
    if len(ok) < nd: return None                                                                  # no same-length span outside the evidence
    return [list(range(s, s + n)) for s in rg.sample(ok, nd)]
NKV = None
@torch.no_grad()
def stream_A(S, seed):
    """mech51.stream_A without the chunk grab; adds useG (32 = 8 layers x 4 KV heads, N) later-use per absolute position."""
    global NKV
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; ids = S['ids']; WN = args.recent; N = S['spans'][-1][1]
    cache = fwd(S, 0, P, None); NKV = cache.layers[FULL[0]].keys.shape[1]
    useG = torch.zeros(len(FULL) * NKV, N, device=DEV)
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
    score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
    isv = torch.zeros(P, dtype=torch.bool, device=DEV); tok = torch.arange(P, device=DEV); H23 = {}; VCc = {}
    for k in range(nC):
        a, b = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; VCc[k] = S['VC'].pop(k).cpu(); L = b - a
        kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
        use = torch.cat([use, torch.zeros(L, device=DEV)]); isv = torch.cat([isv, ids[a:b] == VTOK]); tok = torch.cat([tok, torch.arange(a, b, device=DEV)])
        H = CAP['H']; H23[k] = H[23][ids[a:b] == VTOK].clone(); tot = 0
        mrec = (kind == 2) & (chk != k); ti = tok[mrec]
        for j, li in enumerate(FULL):
            a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys)
            tot = tot + a_.sum((0, 1))
            if len(ti): useG[j * NKV:(j + 1) * NKV, ti] += a_[:, :, mrec].sum(1).view(NKV, -1, len(ti)).sum(1)
            del a_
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
    return cache, dict(kind=kind, chk=chk, cnt=cnt, isv=isv, tok=tok, use=use), useG, VCc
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
# ---------------- one SDPA wrapper for every reading ----------------
BST = {'on': False, 'bias': None, 'lab': None, 'out': {}, 'calls': 0}
_oatt = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn56(module, query, key, value, attention_mask, **kw):
    if not (BST['on'] and module.layer_idx in FULL): return _oatt(module, query, key, value, attention_mask, **kw)
    li = module.layer_idx; nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk = query.shape[1], key.shape[1]; rep = Hq // Hk
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    causal = torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > nc + i, float('-inf'))
    b = BST['bias'].get(li) if BST['bias'] is not None else None          # (Hk, nc) or None
    if b is None: m = causal[None, None]
    else:
        bb = torch.zeros(Hk, nk, dtype=query.dtype, device=query.device); bb[:, :nc] = b.to(query.dtype)
        m = causal[None, None] + bb.repeat_interleave(rep, 0)[None, :, None, :]
    sc_ = kw.get('scaling', getattr(module, 'scaling', None)); BST['calls'] += 1
    lab = BST['lab'][li] if BST['lab'] is not None else None             # (Hk, nc) int8: 0 prefix, 1 old, 2 recent, +4 evidence chunk; -1 pad
    if lab is not None:   # attention share of the last query per query head on evidence / old / recent keys
        ev, old, rc = [], [], []
        for g in range(Hk):
            s = (query[0, g * rep:(g + 1) * rep, -1].float() @ key[0, g].float().T) * sc_
            s = s + (m[0, g * rep:(g + 1) * rep, -1].float() if m.shape[1] > 1 else m[0, 0, -1].float()[None])
            a = torch.softmax(s, -1)[:, :nc]; lg = lab[g]
            ev.append((a * (lg >= 4)).sum(-1)); old.append((a * ((lg % 4) == 1) * (lg >= 0)).sum(-1)); rc.append((a * ((lg % 4) == 2) * (lg >= 0)).sum(-1)); del s, a
        BST['out'][li] = (torch.cat(ev), torch.cat(old), torch.cat(rc))
    return _sdpa(module, query, key, value, m, dropout=0.0, scaling=sc_, is_causal=False)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn56
@torch.no_grad()
def read(cache, mp, sid, kv=None, bias=None, lab=None):
    st = lin_states(cache); orig = kv_of(cache)
    if kv is not None: set_kv(cache, kv)
    BST.update(on=True, bias=bias, lab=lab, out={}, calls=0)
    try:
        L = len(sid); e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        lg = lscore(out.last_hidden_state[0, -1]).cpu(); assert BST['calls'] == len(FULL), BST['calls']
        sh = {k: [[round(float(t[h]), 5) for h in range(len(t))] for t in v] for k, v in BST['out'].items()}
    finally:
        BST.update(on=False, bias=None, lab=None); set_kv(cache, orig); set_lin(cache, st)
    return lg, sh
def gather_kv(cF, sel, src=None, Spos=None):
    """sel: (32, Lsel) target positions per (layer, KV head) cell (sorted); src: same shape source positions (None = sel). Keys of entries
    with src != sel are re-rotated from the source to the target position."""
    out = {}
    for j, li in enumerate(FULL):
        K0, V0 = cF.layers[li].keys[0], cF.layers[li].values[0]; ix = (sel if src is None else src)[j * NKV:(j + 1) * NKV]
        K = torch.stack([K0[h, ix[h]] for h in range(NKV)]); V = torch.stack([V0[h, ix[h]] for h in range(NKV)])
        if src is not None:
            for h in range(NKV):
                d = (src[j * NKV + h] != sel[j * NKV + h]).nonzero().squeeze(1)
                if len(d):
                    pf = Spos[:, src[j * NKV + h, d]]; pt = Spos[:, sel[j * NKV + h, d]]
                    K[h, d] = rerope(K[h, d][None, None], pf, pt)[0, 0]
        out[li] = (K[None], V[None])
    return out
def rerope(K, p_from, p_to):   # ovo_stream54.rerope: K (1, h, n, d) rotated at 3-D positions p_from (3, n) -> p_to
    delta = (p_to - p_from).view(3, 1, -1)
    cos, sin = lm.rotary_emb(torch.zeros(1, K.shape[2], 1, device=K.device, dtype=torch.float32), delta)
    _, Kn = _rope(K.float(), K.float(), cos, sin); return Kn.to(K.dtype)
with torch.no_grad():   # re-rotation self-test (as ovo_stream54)
    _K = torch.randn(1, 4, 50, 256, device=DEV, dtype=torch.bfloat16); _p = torch.randint(0, 5000, (3, 50), device=DEV); _q = torch.randint(0, 5000, (3, 50), device=DEV)
    _e0 = float((rerope(_K, _p, _p) - _K).abs().max()); _e1 = float((rerope(rerope(_K.float(), _p, _q), _q, _p) - _K.float()).abs().max())
    print('rerope self-test: identity %.2e, round-trip %.2e' % (_e0, _e1), flush=True); assert _e0 < 1e-2 and _e1 < 5e-2
def full_sel(base, old):   # base: (pre, rec) positions; old: (32, K) -> (32, P + K + nrec) sorted
    pre, rec = base; C = old.shape[0]
    return torch.cat([pre[None].expand(C, -1), old.sort(1).values, rec[None].expand(C, -1)], 1)
def bias_of(sel_old_bias, nP, nR):   # (32, K) bias on old -> per layer (Hk, Lsel)
    C = sel_old_bias.shape[0]; z = torch.zeros(C, nP, device=DEV); zr = torch.zeros(C, nR, device=DEV); B = torch.cat([z, sel_old_bias, zr], 1)
    return {li: B[j * NKV:(j + 1) * NKV] for j, li in enumerate(FULL)}
def jacc(B):   # B (C, Nold) bool -> pairwise Jaccard (C, C)
    Bf = B.float(); I = Bf @ Bf.T; n = Bf.sum(1); return I / (n[:, None] + n[None] - I).clamp_min(1)
def sel_stats(old, Nold, P):
    C = old.shape[0]; B = torch.zeros(C, Nold, dtype=torch.bool, device=DEV); B.scatter_(1, old - P, True)
    cov = B.any(0); k = B.sum(0)[cov].float(); J = jacc(B); lay = torch.arange(C, device=DEV) // NKV
    off = ~torch.eye(C, dtype=torch.bool, device=DEV); same = (lay[:, None] == lay[None]) & off; diff = lay[:, None] != lay[None]
    return dict(cover=round(float(cov.float().mean()), 5), k_mean=round(float(k.mean()), 3), k_hist=[int((k == t).sum()) for t in range(1, 33)],
                jac_within_layer=round(float(J[same].mean()), 4), jac_across_layers=round(float(J[diff].mean()), 4)), B
def one_video(v, Bc):
    qs = [i for i in qof(v) if i not in DONE]
    t0 = time.time(); S = gpuS(Bc); nC = len(S['spans']); mp = maxpos(S, nC - 1); P = S['P']; N = S['spans'][-1][1]
    seed = 0 * 100003 + int(SIDX[v])
    cA, meta, useG, VCc = stream_A(S, seed); tA = time.time() - t0
    cF = prefill_F(S, VCc); del VCc; tF = time.time() - t0 - tA
    kind, tokA = meta['kind'], meta['tok']; assert bool((tokA[1:] > tokA[:-1]).all())
    rec = tokA[kind == 2]; rs = int(rec.min()); assert bool((rec == torch.arange(rs, N, device=DEV)).all()), 'recent window not contiguous'
    pre = torch.arange(P, device=DEV); assert bool((tokA[kind == 0] == pre).all())
    oldA = tokA[(kind == 1) | (kind == 4)]; K = len(oldA); Nold = rs - P; C = len(FULL) * NKV; base = (pre, rec)
    usum = useG.sum(0); chkerr = float((usum[tokA] - meta['use']).abs().max() / meta['use'].abs().max().clamp_min(1e-9))
    sc = useG[:, P:rs]; us = usum[P:rs]
    gen = lambda s: torch.Generator(device=DEV).manual_seed(zlib.crc32(f'{v}|{s}'.encode()))
    OLD = {}
    OLD['A_mask'] = oldA[None].expand(C, -1)
    OLD['topsum'] = (us.topk(K).indices + P)[None].expand(C, -1)
    OLD['head_self'] = sc.topk(K, dim=1).indices + P
    for s in (1, 2):
        pm = torch.randperm(Nold, generator=gen(f'shuf{s}'), device=DEV); OLD[f'head_shuf{s}'] = pm[OLD['head_self'] - P] + P
    g_ = gen('rand'); OLD['head_rand'] = torch.stack([torch.randperm(Nold, generator=g_, device=DEV)[:K] for _ in range(C)]) + P
    # head_global: top C*K of all (cell, token) scores; unequal cells -> pad to the longest with bias -inf
    flat = sc.reshape(-1).topk(C * K).indices; cell = flat // Nold; tk = flat % Nold + P; ncell = torch.bincount(cell, minlength=C); Lg = int(ncell.max())
    glob_old = torch.zeros(C, Lg, dtype=torch.long, device=DEV); glob_pad = torch.ones(C, Lg, dtype=torch.bool, device=DEV)
    for c_ in range(C):
        t_ = tk[cell == c_].sort().values; glob_old[c_, :len(t_)] = t_; glob_pad[c_, :len(t_)] = False
        if len(t_) < Lg: glob_old[c_, len(t_):] = P   # padded slots point at the first old token and are masked out
    st = {}; Bs = {}
    for nm in ('A_mask', 'topsum', 'head_self', 'head_shuf1', 'head_rand'): st[nm], Bs[nm] = sel_stats(OLD[nm], Nold, P)
    st['head_global_cells'] = ncell.tolist()
    massc = sc.sum(1); st['laterUse_mass_per_cell'] = R4(massc / massc.sum())
    ovA = Bs['head_self'] & Bs['A_mask'][0:1]; st['head_self_in_A_frac'] = round(float(ovA.sum() / Bs['head_self'].sum()), 4)
    # card 4 samples
    eps = args.eps * float(us[us > 0].median()); PS = {}
    for s in range(args.seeds):
        u = torch.rand(Nold, generator=gen(f'u{s}'), device=DEV).clamp_min(1e-12)
        for gname, gam in (('ps05', 0.5), ('ps0', 0.0)):
            w = (us + eps) ** gam; pr = w / u; tp = pr.topk(K + 1); kept = tp.indices[:K]; tau = tp.values[K]
            bia = torch.log(torch.clamp(tau / w[kept], min=1.0)); o = kept.argsort(); kept = kept[o] + P; bia = bia[o]
            PS[(gname, s)] = (kept, bia)
            st[f'{gname}_s{s}_bias'] = dict(median=round(float(bia.median()), 3), max=round(float(bia.max()), 3), frac_pos=round(float((bia > 0).float().mean()), 4),
                                            sumw=round(float(torch.exp(bia).sum()), 1), Nold=Nold, inA=round(float(torch.isin(kept, oldA).float().mean()), 4))
    labbase = torch.zeros(N, dtype=torch.int8, device=DEV); labbase[P:rs] = 1; labbase[rs:] = 2
    if args.smoke: print('MEM GB %.1f peak %.1f; P %d N %d Nold %d K %d nrec %d useG check %.2e eps %.3g' % (torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9, P, N, Nold, K, len(rec), chkerr, eps), flush=True)
    np.savez_compressed(f'{NPZ}/{v}.npz', useG=sc.half().cpu().numpy(), head_self=(OLD['head_self'] - P).int().cpu().numpy(), oldA=(oldA - P).int().cpu().numpy(),
                        cntA=meta['cnt'][(kind == 1) | (kind == 4)].cpu().numpy(), chk_old=kid_of(S)[P:rs].int().cpu().numpy(), P=P, rs=rs)
    fo.write(json.dumps(dict(kind='video', video=v, nC=nC, P=P, N=N, Nold=Nold, K=K, nrec=len(rec), useG_check=chkerr, eps=eps, stats=st,
                             sec_stream=round(tA, 1), sec_prefill=round(tF, 1))) + '\n'); fo.flush()
    SEL_ = {nm: full_sel(base, o) for nm, o in OLD.items()}
    gsel = full_sel(base, glob_old)   # sorting moves padded slots (= P) to the front of the old part; recompute pad mask by duplicates
    gpadm = torch.cat([torch.zeros(C, P, dtype=torch.bool, device=DEV), glob_pad.sort(1, descending=True).values, torch.zeros(C, len(rec), dtype=torch.bool, device=DEV)], 1)
    gbias = {li: torch.where(gpadm[j * NKV:(j + 1) * NKV], float('-inf'), 0.0) for j, li in enumerate(FULL)}
    for i in qs:
        t1 = time.time(); x = QALL[i]; assert len(x['options']) == 4; sid = suffix(x, post_q); evk = evchunks(x, nC); rsp = randspans(x, evk, nC)
        evpos = torch.cat([torch.arange(*S['spans'][k], device=DEV) for k in evk]); lab = labbase.clone(); lab[evpos] += 4
        def labs(sel, pad=None):
            L_ = lab[sel]
            if pad is not None: L_ = torch.where(pad, torch.full_like(L_, -1), L_)
            return {li: L_[j * NKV:(j + 1) * NKV] for j, li in enumerate(FULL)}
        R = {}
        def put(nm, r): R[nm] = dict(lg=R4(r[0]), sh=r[1])
        put('F', read(cF, mp, sid, lab={li: lab[None].expand(NKV, -1) for li in FULL}))
        if args.smoke and i == qs[0]:   # gather path with all positions must reproduce the plain full-KV reading
            allp = torch.arange(N, device=DEV)[None].expand(C, -1); rr = read(cF, mp, sid, kv=gather_kv(cF, allp), lab={li: lab[None].expand(NKV, -1) for li in FULL})
            print('SMOKE gather-all vs F max |dlg| %.4g' % float((rr[0] - torch.tensor(R['F']['lg'])).abs().max()), flush=True)
        labA = lab[tokA]; put('A_stream', read(cA, mp, sid, lab={li: labA[None].expand(NKV, -1) for li in FULL}))
        for nm, sel in SEL_.items(): put(nm, read(cF, mp, sid, kv=gather_kv(cF, sel), lab=labs(sel)))
        put('head_global', read(cF, mp, sid, kv=gather_kv(cF, gsel), bias=gbias, lab=labs(gsel, gpadm)))
        # content control: head_self with evidence-chunk old tokens replaced by the same-offset tokens of span rand0 (keys re-rotated)
        mapf = torch.arange(N, device=DEV)
        for ke, ko in (zip(evk, rsp[0]) if rsp is not None else []):
            ae, be = S['spans'][ke]; ao, bo = S['spans'][ko]
            ve = (S['ids'][ae:be] == VTOK).nonzero().squeeze(1) + ae; vo = (S['ids'][ao:bo] == VTOK).nonzero().squeeze(1) + ao
            te = (S['ids'][ae:be] != VTOK).nonzero().squeeze(1) + ae; to = (S['ids'][ao:bo] != VTOK).nonzero().squeeze(1) + ao
            if len(vo): mapf[ve] = vo[torch.arange(len(ve), device=DEV) % len(vo)]
            if len(to): mapf[te] = to[torch.arange(len(te), device=DEV) % len(to)]
        mapf[rs:] = torch.arange(rs, N, device=DEV)   # recent window untouched
        selb = SEL_['head_self']; srcb = mapf[selb]
        if rsp is not None: put('head_self_evswap', read(cF, mp, sid, kv=gather_kv(cF, selb, srcb, S['pos'][:, 0]), lab=labs(selb)))
        for (gname, s), (kept, bia) in PS.items():
            sel = full_sel(base, kept[None].expand(C, -1)); kvp = gather_kv(cF, sel); lb = labs(sel); nR = len(rec)
            if gname == 'ps05':
                put(f'ps05_w_s{s}', read(cF, mp, sid, kv=kvp, bias=bias_of(bia[None].expand(C, -1), P, nR), lab=lb))
                put(f'ps05_nw_s{s}', read(cF, mp, sid, kv=kvp, lab=lb))
                pm = torch.randperm(K, generator=gen(f'bshuf{s}'), device=DEV)
                put(f'ps05_shuf_s{s}', read(cF, mp, sid, kv=kvp, bias=bias_of(bia[pm][None].expand(C, -1), P, nR), lab=lb))
            else:
                put(f'ps0_w_s{s}', read(cF, mp, sid, kv=kvp, bias=bias_of(bia[None].expand(C, -1), P, nR), lab=lb))
                put(f'ps0_nw_s{s}', read(cF, mp, sid, kv=kvp, lab=lb))
            del kvp
        # evidence retention per selection
        evold = evpos[evpos < rs]; cov = {}
        for nm in ('A_mask', 'topsum', 'head_self', 'head_shuf1', 'head_rand'):
            if len(evold) == 0: cov[nm] = None; continue
            Be = Bs[nm][:, evold - P]; cov[nm] = dict(cells_with_ev=int(Be.any(1).sum()), ev_tok_any=round(float(Be.any(0).float().mean()), 4),
                                                       ev_frac_per_cell=round(float(Be.float().mean()), 4), ev_cells_per_layer=[int(Be[j * NKV:(j + 1) * NKV].any(1).sum()) for j in range(len(FULL))])
        for (gname, s), (kept, _) in PS.items():
            if s == 0 and len(evold): cov[f'{gname}_s0'] = dict(ev_tok_any=round(float(torch.isin(evold, kept).float().mean()), 4))
        row = dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], nC=nC, evk=[evk[0], evk[-1]], rand0=[rsp[0][0], rsp[0][-1]] if rsp is not None else None, n_ev=len(evpos), n_ev_old=len(evold),
                   ev_in_recent=int((evpos >= rs).sum()), cov=cov, R=R)
        row['sec_q'] = round(time.time() - t1, 1); fo.write(json.dumps(row) + '\n'); fo.flush()
        print('  q', i, 'F', int(R['F']['lg'].index(max(R['F']['lg']))) == x['gt'], 'A', int(R['A_stream']['lg'].index(max(R['A_stream']['lg']))) == x['gt'],
              'Amask', int(R['A_mask']['lg'].index(max(R['A_mask']['lg']))) == x['gt'], 'sec', row['sec_q'], flush=True)
        torch.cuda.empty_cache()
    print(v, 'chunks', nC, 'stream s', round(tA, 1), 'prefill s', round(tF, 1), 'total s', round(time.time() - t0, 1), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    del cA, cF, S, useG, SEL_, OLD, PS, Bs; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
from concurrent.futures import ThreadPoolExecutor
todo = [v for v in vids if [i for i in qof(v) if i not in DONE]]
if args.smoke:
    v = todo[0] if todo else vids[0]; keepq = qof(v)[:args.smoke]; DONE |= set(i for i in qof(v) if i not in keepq)
EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(cpu_full, todo[0])} if todo else {}
for j, v in enumerate(todo):
    Bc = fut.pop(v).result()
    if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(cpu_full, todo[j + 1])
    one_video(v, Bc); del Bc
    if args.smoke: break
print('ALL_DONE', flush=True)
