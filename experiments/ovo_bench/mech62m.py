"""ovo-62 follow-up (mass shares): same as mech62.py plus, for every question, the attention share of the question queries on old memory / recent window / prefix per layer.
ovo-62 (2026-11-04): ideation run 17 card 1, streaming version of solved surrogate values. One job = one video; every stream is a
full stream (storage changes later forward passes), all streams use one manual attention kernel (bias 0 where none).
  S1  store A as is (mech51/55 stream; A reads without any count bias)
  S2nosolve  S2 code path with the solve switched off (must equal S1 bit for bit; smoke only)
  S2  store A keep / evict unchanged; when A groups a chunk, the kept representatives get solved values + one mass bias each
      (probes = queries of all tokens of the next <=9 chunks, stored while the chunk is ungrouped, then dropped)
  S3  as S2, mass bias only, values unchanged
  S4  every chunk leaving the recent window -> m4 entries at uniform positions + solved values / biases; when the budget is full,
      the oldest adjacent pair with the smallest combined span is merged (their entries treated as the original, re-solved to
      ceil(n/2) entries at every other position); merge probes = 2 stored probe queries per block per layer per KV head (counted)
      + queries of the current recent window (temporary)
  S5  as S4, positions chosen greedily (column subset selection on probe attention), entries per block by a global threshold on
      the per-entry error decrease (running, mean target m4)
  S6  as S2, probes = queries of another video's 9-s segment (pre-RoPE, rotated to this video's positions)"""
import os, sys, json, time, math, argparse, random, collections
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', default='data/qsel51.json'); ap.add_argument('--vi', type=int, required=True); ap.add_argument('--outdir', required=True)
ap.add_argument('--modes', default='S1,S2,S3,S6,S4,S5'); ap.add_argument('--stop', type=int, default=0)
ap.add_argument('--M', type=int, default=8192); ap.add_argument('--recent', type=int, default=1024); ap.add_argument('--nq', type=int, default=128)
ap.add_argument('--seed_index', default='r47_seed_index.json'); ap.add_argument('--after', type=int, default=9); ap.add_argument('--lam', type=float, default=1e-2)
ap.add_argument('--m4', type=int, default=8); ap.add_argument('--p', type=int, default=2); ap.add_argument('--nbank', type=int, default=32); ap.add_argument('--mmax', type=int, default=24)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m38lib import *
import torch, numpy as np, torch.nn.functional as Fn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
SEL = json.load(open(args.qsel)); VALL = sorted(SEL['videos']); SIDX = json.load(open(args.seed_index))
V0 = VALL[args.vi]; DON = VALL[(args.vi + 1) % len(VALL)]
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
QIDS = sorted(i for i in QALL if QALL[i]['video_rel'] == V0)
os.makedirs(args.outdir, exist_ok=True); OUT = f'{args.outdir}/{V0}.jsonl'
DONE = collections.defaultdict(set); SDONE = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: r = json.loads(l)
        except Exception: continue
        if r.get('kind') == 'stream': SDONE.add(r['mode'])
        else: DONE[r['mode']].add(r['id'])
fo = open(OUT, 'a'); GPU = torch.cuda.get_device_name(0)
def R4(t): return [round(float(u), 4) for u in t]
_FA = ALL_ATTENTION_FUNCTIONS['flash_attention_2']
BIAS = {'on': False, 'b': {}}
def _att(module, q, k, v, *a, **kw):
    if not BIAS['on']: return _FA(module, q, k, v, *a, **kw)
    scaling = kw['scaling']; li = module.layer_idx; L = q.shape[2]; N = k.shape[2]; rep = q.shape[1] // k.shape[1]; b = BIAS['b'].get(li)
    if b is not None: assert b.shape[1] == N - L, (b.shape, N, L)
    out = torch.empty(q.shape[0], L, q.shape[1], q.shape[3], dtype=q.dtype, device=q.device)
    causal = torch.arange(N, device=q.device)[None] > (N - L + torch.arange(L, device=q.device))[:, None]
    for g in range(k.shape[1]):
        s = (q[0, g * rep:(g + 1) * rep].float() @ k[0, g].float().T) * scaling
        if b is not None and b.shape[1] > 0: s[:, :, :b.shape[1]] += b[g][None, None]
        s.masked_fill_(causal[None], float('-inf')); a_ = torch.softmax(s, -1); del s
        out[0, :, g * rep:(g + 1) * rep] = (a_ @ v[0, g].float()).transpose(0, 1).to(q.dtype); del a_
    return out, None
ALL_ATTENTION_FUNCTIONS['flash_attention_2'] = _att
def qpre(h, li):
    A = lm.layers[li].self_attn; L = h.shape[0]
    q, _ = torch.chunk(A.q_proj(h).view(L, -1, A.head_dim * 2), 2, dim=-1); return A.q_norm(q).transpose(0, 1)      # (Hq, L, D) pre-RoPE
def rope(q, pos):
    cos, sin = lm.rotary_emb(q[None], pos); q2, _ = apply_rotary_pos_emb(q[None], q[None], cos, sin); return q2[0]
def qproj(h, li, pos): return rope(qpre(h, li), pos)
@torch.no_grad()
def ans(cache, mp, sid, bias=None, capq=False):
    st = lin_states(cache); orig = kv_of(cache)
    BIAS['on'] = True; BIAS['b'] = bias or {}; CAP['on'] = capq; CAP['H'] = {}
    try:
        L = len(sid); e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True); lg = lscore(out.last_hidden_state[0, -1]).cpu()
        Q = {li: qproj(CAP['H'][li], li, p) for li in FULL} if capq else None
    finally:
        BIAS['on'] = False; BIAS['b'] = {}; CAP['on'] = False; CAP['H'] = {}; set_kv(cache, orig); set_lin(cache, st)
    return lg, Q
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
NL8 = len(FULL)
# ---------------- solver (batched over 8 layers x KV heads) ----------------
def solve(Kt, Vt, bt, Qp, wq, Ks, lam, fit_values=True, iters=15):
    """Kt, Vt (nL, H, nb, D) target entries, bt (nL, H, nb) target bias or None; Qp (nL, H, R, D) probe rows; wq (R,) weights;
    Ks (nL, H, m, D) kept keys. beta: damped Gauss-Newton on the weighted squared log-mass error; U: ridge least squares on the
    block-normalised read-out, shrunk toward the target mean value. returns U (nL,H,m,D) bf16 or None, beta (nL,H,m) fp32, fit."""
    nL, H, nb, D = Kt.shape; m = Ks.shape[2]; R = Qp.shape[2]; B_ = nL * H; sc = 1.0 / math.sqrt(D)
    Q = Qp.reshape(B_, R, D).float(); w = (wq / wq.sum()).float()
    Sb = torch.bmm(Q, Kt.reshape(B_, nb, D).float().transpose(1, 2)) * sc
    if bt is not None: Sb = Sb + bt.reshape(B_, 1, nb)
    Z = torch.logsumexp(Sb, -1); O = torch.bmm(torch.softmax(Sb, -1), Vt.reshape(B_, nb, D).float()); del Sb
    S2 = torch.bmm(Q, Ks.reshape(B_, m, D).float().transpose(1, 2)) * sc
    beta = torch.full((B_, m), math.log(max(nb, 1) / m), device=DEV)
    if bt is not None: beta = beta + torch.logsumexp(bt.reshape(B_, nb), -1)[:, None] - math.log(nb)
    def loss(b): return (w * (torch.logsumexp(S2 + b[:, None], -1) - Z) ** 2).sum(-1)
    lo = loss(beta); I = torch.eye(m, device=DEV)
    for _ in range(iters):
        t = S2 + beta[:, None]; p = torch.softmax(t, -1); r = torch.logsumexp(t, -1) - Z
        g = (p * (w * r)[..., None]).sum(1); Hm = p.transpose(1, 2) @ (p * w[None, :, None])
        dmp = 1e-3 * Hm.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] + 1e-9
        dl = torch.linalg.solve(Hm + dmp * I, g[..., None])[..., 0]
        nb_ = (beta - dl).clamp(-20, 30); ln = loss(nb_); bad = ln > lo
        if bool(bad.any()):
            nb2 = (beta - 0.5 * dl).clamp(-20, 30); ln2 = loss(nb2); nb_ = torch.where(bad[:, None], torch.where((ln2 < lo)[:, None], nb2, beta), nb_); ln = torch.where(bad, torch.minimum(ln2, lo), ln)
        beta, lo = nb_, ln
    Wt = torch.softmax(S2 + beta[:, None], -1); U = None
    if fit_values:
        sw = w.sqrt()[None, :, None]; Wr = Wt * sw; Or = O * sw; WtW = Wr.transpose(1, 2) @ Wr
        rr = lam * WtW.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] + 1e-8; U0 = Vt.reshape(B_, nb, D).float().mean(1, keepdim=True).expand(-1, m, -1)
        U = torch.linalg.solve(WtW + rr * I, Wr.transpose(1, 2) @ Or + rr * U0); O2 = Wt @ U
    else: O2 = None
    fit = dict(dz=float((w * (torch.logsumexp(S2 + beta[:, None], -1) - Z).abs()).sum(-1).mean()))
    if O2 is not None: fit['rel'] = float(((((O2 - O) ** 2).sum(-1) * w).sum(-1).sqrt() / (((O ** 2).sum(-1) * w).sum(-1).sqrt())).mean())
    return (U.reshape(nL, H, m, D).to(torch.bfloat16) if U is not None else None), beta.reshape(nL, H, m), fit
def rows_kv(Qs, Hkv):
    """(nL, Hq, n, D) query stack -> (nL, Hkv, rep*n, D) probe rows per KV head (heads g*rep..(g+1)*rep-1 read KV head g)."""
    nL, Hq, n, D = Qs.shape; rep = Hq // Hkv; return Qs.reshape(nL, Hkv, rep * n, D)
def medoids(X, p):
    """X (B_, R, D) -> p medoid rows per problem of a p-means clustering (farthest-point init, 5 Lloyd steps)."""
    B_, R, D = X.shape; Xf = X.float(); cs = [Xf[torch.arange(B_), ((Xf - Xf.mean(1, keepdim=True)) ** 2).sum(-1).argmax(-1)]]
    for _ in range(p - 1):
        d = torch.stack([((Xf - c[:, None]) ** 2).sum(-1) for c in cs]).min(0).values; cs.append(Xf[torch.arange(B_), d.argmax(-1)])
    C = torch.stack(cs, 1)
    for _ in range(5):
        a = torch.cdist(Xf, C).argmin(-1); C = torch.stack([(Xf * (a == j)[..., None]).sum(1) / (a == j).sum(1).clamp_min(1)[:, None] for j in range(p)], 1)
    idx = torch.cdist(C, Xf).argmin(-1); return torch.gather(X, 1, idx[..., None].expand(-1, -1, D))
def greedy(Kt, bt, Qp, wq, cand_max):
    """column subset selection on the probes' attention over target entries; returns selection order and per-step error decrease."""
    nL, H, nb, D = Kt.shape; B_ = nL * H; R = Qp.shape[2]; sc = 1.0 / math.sqrt(D); w = (wq / wq.sum()).float()
    Sb = torch.bmm(Qp.reshape(B_, R, D).float(), Kt.reshape(B_, nb, D).float().transpose(1, 2)) * sc
    if bt is not None: Sb = Sb + bt.reshape(B_, 1, nb)
    A = torch.softmax(Sb, -1); del Sb
    G = torch.einsum('brn,r,brm->nm', A, w, A) / B_; sel, gains = [], []
    for _ in range(min(cand_max, nb)):
        d = G.diagonal().clamp_min(1e-12); sc_ = (G ** 2).sum(0) / d
        if sel: sc_[torch.tensor(sel, device=DEV)] = -1
        j = int(sc_.argmax()); gains.append(float(sc_[j])); sel.append(j)
        G = G - torch.outer(G[:, j], G[j, :]) / G[j, j].clamp_min(1e-12)
    return sel, gains
# ---------------- streams ----------------
VCC = {}                     # vision features cached on CPU by the first stream of the job (identical inputs for all streams)
def prep_vis(S, k):
    if k in VCC: S['VC'][k] = VCC[k].to(DEV)
    else:
        f = vis(S, k); VCC[k] = f.cpu()
def fwdB(S, a, b, cache, ks, B):
    for k in ks: prep_vis(S, k)
    BIAS['on'] = True; BIAS['b'] = B
    try: return fwd(S, a, b, cache, ks)
    finally: BIAS['on'] = False; BIAS['b'] = {}
def sync(): torch.cuda.synchronize()
@torch.no_grad()
def stream(S, mode, seed, grab=(), stop=None, bank=None, bank_ch=None):
    """returns cache, meta (kind, chk, blk), bias dict, blocks table, grabbed KV {chunk: [(K, V)] per layer}, stats."""
    torch.manual_seed(seed)
    nC = len(S['spans']) if stop is None else min(stop, len(S['spans'])); P = S['P']; ids = S['ids']; WN = args.recent
    amode = mode in ('S1', 'S2', 'S3', 'S6', 'S2nosolve', 'bank'); bmode = mode in ('S4', 'S5'); need_q = mode in ('S2', 'S3', 'S2nosolve', 'S4', 'S5')
    cache = fwdB(S, 0, P, None, [], {})
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
    score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
    isv = torch.zeros(P, dtype=torch.bool, device=DEV); tok = torch.arange(P, device=DEV); blk = torch.full((P,), -1, dtype=torch.long, device=DEV)
    Hkv = cache.layers[FULL[0]].keys.shape[1]; B = {li: torch.zeros(Hkv, P, device=DEV) for li in FULL}
    H23 = {}; G = {}; Qst = {}; BANK = {}; blocks = []; nblk = [0]; taus = collections.deque(maxlen=512)
    st = dict(solve_s=0.0, vis_s=0.0, n_solve=0, n_merge=0, m_new=[], fit_rel=[], fit_dz=[], max_qstore=0)
    def kv(li): return cache.layers[li].keys, cache.layers[li].values
    def cost():
        if amode: return len(kind)
        mb = sum(b_['m'] for b_ in blocks); return P + int((kind == 2).sum()) + mb * (1 + 8 / 4096) + len(blocks) * (args.p / 2)
    def probes_for(kk, k):
        cs = [c for c in range(kk + 1, min(kk + args.after, k) + 1)]
        if mode == 'S6':
            qs = []
            for j, c in enumerate(cs):
                dq = bank[bank_ch[(kk % args.nbank) * args.after + j]]; a, b = S['spans'][c]; Lt = b - a; Ld = dq.shape[2]
                pos = S['pos'][:, :, a:b][:, :, torch.arange(Ld, device=DEV) % Lt]
                qs.append(torch.stack([rope(dq[jj].to(DEV), pos) for jj in range(NL8)]))
            return torch.cat(qs, 2) if qs else None
        return torch.cat([Qst[c] for c in cs if c in Qst], 2) if any(c in Qst for c in cs) else None
    def replace_slot(i0, i1, Knew, Vnew, bnew, meta_new):
        nonlocal kind, chk, score, cnt, use, isv, tok, blk
        for j, li in enumerate(FULL):
            K, Vv = kv(li)
            cache.layers[li].keys = torch.cat([K[:, :, :i0], Knew[j][None].to(K.dtype), K[:, :, i1:]], 2)
            cache.layers[li].values = torch.cat([Vv[:, :, :i0], Vnew[j][None].to(Vv.dtype), Vv[:, :, i1:]], 2)
            B[li] = torch.cat([B[li][:, :i0], bnew[j], B[li][:, i1:]], 1)
        n = Knew.shape[2]
        def c3(t, val): return torch.cat([t[:i0], val, t[i1:]])
        kind = c3(kind, torch.full((n,), 1, dtype=torch.int8, device=DEV)); chk = c3(chk, torch.full((n,), -2, dtype=torch.long, device=DEV))
        score = c3(score, torch.zeros(n, device=DEV)); cnt = c3(cnt, torch.ones(n, dtype=torch.long, device=DEV)); use = c3(use, torch.zeros(n, device=DEV))
        isv = c3(isv, torch.ones(n, dtype=torch.bool, device=DEV)); tok = c3(tok, meta_new['tok']); blk = c3(blk, torch.full((n,), meta_new['blk'], dtype=torch.long, device=DEV))
    def tau_now():
        allg = sorted((g_ for gs in taus for g_ in gs), reverse=True); K_ = args.m4 * len(taus)
        return allg[min(K_, len(allg)) - 1] if allg else None
    def nkeep(gains, cap):
        t = tau_now()
        if t is None: return min(args.m4, cap)
        n = 0
        for g_ in gains:
            if g_ >= t: n += 1
            else: break
        return max(1, min(n, cap))
    for k in range(nC):
        a, b = S['spans'][k]; L = b - a; sync(); tv = time.time(); prep_vis(S, k); sync(); st['vis_s'] += time.time() - tv
        CAP['on'] = True; CAP['H'] = {}
        cache = fwdB(S, a, b, cache, [k], B); CAP['on'] = False; S['VC'].pop(k, None)
        if k in grab: G[k] = [(cache.layers[li].keys[:, :, -L:].cpu(), cache.layers[li].values[:, :, -L:].cpu()) for li in FULL]
        kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
        use = torch.cat([use, torch.zeros(L, device=DEV)]); isv = torch.cat([isv, ids[a:b] == VTOK]); tok = torch.cat([tok, torch.arange(a, b, device=DEV)])
        blk = torch.cat([blk, torch.full((L,), -1, dtype=torch.long, device=DEV)])
        for li in FULL: B[li] = torch.cat([B[li], torch.zeros(Hkv, L, device=DEV)], 1)
        H = CAP['H']
        if need_q: Qst[k] = torch.stack([qproj(H[li], li, S['pos'][:, :, a:b]) for li in FULL])
        if mode == 'bank' and bank_ch is not None and k in bank_ch: BANK[k] = torch.stack([qpre(H[li], li) for li in FULL]).cpu()
        if amode:
            H23[k] = H[23][ids[a:b] == VTOK].clone(); tot = 0
            for li in FULL: tot = tot + att_(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys).sum((0, 1))
            use += tot * ((kind == 2) & (chk != k)).float()
            keep = torch.ones(len(kind), dtype=torch.bool, device=DEV)
            while True:
                rec = kind == 2; rchunks = torch.unique(chk[rec])
                if int(rec.sum()) <= WN or len(rchunks) <= 1: break
                kk = int(rchunks.min()); m_ = rec & (chk == kk); kind[m_] = 4; score[m_] = use[m_]
            while int(keep.sum()) > args.M and bool((kind == 4).any()):
                kk = int(chk[kind == 4].min()); m_ = (kind == 4) & (chk == kk)
                mi = m_.nonzero().squeeze(1); lv = mi[isv[mi]]; uv = use[lv]; Hk = H23.pop(kk); Gr = group(Hk)
                kind[m_] = 3; keep[mi] = False; reps = []
                for g in Gr:
                    r = lv[g[uv[g].argmax()]]; kind[r] = 1; keep[r] = True; cnt[r] = len(g); score[r] = uv[g].sum(); reps.append(int(r))
                if mode in ('S2', 'S3', 'S6') and reps:
                    sync(); t0 = time.time(); Qs = probes_for(kk, k)
                    if Qs is not None:
                        ri = torch.tensor(sorted(reps), device=DEV)
                        Kt = torch.stack([kv(li)[0][0][:, mi] for li in FULL]); Vt = torch.stack([kv(li)[1][0][:, mi] for li in FULL]); Ks = Kt[:, :, torch.searchsorted(mi, ri)]
                        Qp = rows_kv(Qs, Hkv); wq = torch.ones(Qp.shape[2], device=DEV)
                        U, beta, fit = solve(Kt, Vt, None, Qp, wq, Ks, args.lam, fit_values=(mode != 'S3'))
                        for j, li in enumerate(FULL):
                            B[li][:, ri] = beta[j]
                            if U is not None: cache.layers[li].values[0][:, ri] = U[j].to(cache.layers[li].values.dtype)
                        st['n_solve'] += 1; st['fit_dz'].append(fit['dz']); st['fit_rel'].append(fit.get('rel', float('nan')))
                    sync(); st['solve_s'] += time.time() - t0
            cap_ = max(0, args.M - P - int((kind == 2).sum()) - int(((kind == 4) & keep).sum())); stm = (kind == 1) & keep
            if int(stm.sum()) > cap_:
                si = stm.nonzero().squeeze(1); km = torch.zeros(len(si), dtype=torch.bool, device=DEV); km[score[si].argsort(descending=True)[:cap_]] = True
                keep[si[~km]] = False
            if not bool(keep.all()):
                ki = keep.nonzero().squeeze(1)
                for li in FULL:
                    Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, ki]; Lr.values = Lr.values[:, :, ki]; B[li] = B[li][:, ki]
                kind, chk, score, cnt, use, isv, tok, blk = kind[ki], chk[ki], score[ki], cnt[ki], use[ki], isv[ki], tok[ki], blk[ki]
            assert int(kind.eq(3).sum()) == 0 and cache.layers[FULL[0]].keys.shape[2] == len(kind) == B[FULL[0]].shape[1]
            for kk in [c for c in H23 if not bool(((chk == c) & ((kind == 2) | (kind == 4))).any())]: H23.pop(kk)
            assert len(kind) <= args.M
            ung = chk[(kind == 2) | (kind == 4)]; lo_ = int(ung.min()) if len(ung) else k
            for c in [c for c in Qst if c <= lo_]: Qst.pop(c)
        else:
            # ---- block modes: compress every chunk that leaves the recent window, then merge while over budget
            while True:
                rec = kind == 2; rchunks = torch.unique(chk[rec])
                if int(rec.sum()) <= WN or len(rchunks) <= 1: break
                kk = int(rchunks.min()); mi = (rec & (chk == kk)).nonzero().squeeze(1); i0, i1 = int(mi[0]), int(mi[-1]) + 1; assert i1 - i0 == len(mi)
                sync(); t0 = time.time()
                Kt = torch.stack([kv(li)[0][0][:, i0:i1] for li in FULL]); Vt = torch.stack([kv(li)[1][0][:, i0:i1] for li in FULL]); nb = i1 - i0
                Qs = probes_for(kk, k); Qp = rows_kv(Qs, Hkv); wq = torch.ones(Qp.shape[2], device=DEV)
                if mode == 'S4': m = min(args.m4, nb); sel = [int(round(u)) for u in np.linspace(0, nb - 1, m + 2)[1:-1]]
                else:
                    order, gains = greedy(Kt, None, Qp, wq, min(args.mmax, nb)); m = nkeep(gains, min(args.mmax, nb)); sel = sorted(order[:m]); taus.append(gains)
                si = torch.tensor(sel, device=DEV); U, beta, fit = solve(Kt, Vt, None, Qp, wq, Kt[:, :, si], args.lam)
                pr = medoids(Qp.reshape(-1, Qp.shape[2], Qp.shape[3]), args.p).reshape(NL8, Hkv, args.p, -1).to(torch.bfloat16)
                bid = nblk[0]; nblk[0] += 1
                replace_slot(i0, i1, Kt[:, :, si], U, beta, dict(tok=tok[i0:i1][si], blk=bid))
                blocks.append(dict(id=bid, c0=kk, c1=kk, m=m, pr=pr)); st['n_solve'] += 1; st['m_new'].append(m); st['fit_rel'].append(fit['rel']); st['fit_dz'].append(fit['dz'])
                sync(); st['solve_s'] += time.time() - t0
            while cost() > args.M and len(blocks) >= 2:
                sync(); t0 = time.time()
                sp = [b_['c1'] - b_['c0'] + 1 for b_ in blocks]; j = min(range(len(blocks) - 1), key=lambda i: (sp[i] + sp[i + 1], i))
                ba, bb = blocks[j], blocks[j + 1]
                ix = ((blk == ba['id']) | (blk == bb['id'])).nonzero().squeeze(1); e0, e1 = int(ix[0]), int(ix[-1]) + 1; assert e1 - e0 == len(ix) == ba['m'] + bb['m']
                Kt = torch.stack([kv(li)[0][0][:, e0:e1] for li in FULL]); Vt = torch.stack([kv(li)[1][0][:, e0:e1] for li in FULL]); bt = torch.stack([B[li][:, e0:e1] for li in FULL]); n2 = e1 - e0
                prs = torch.cat([ba['pr'], bb['pr']], 2).float()
                wc = [c for c in Qst if bool(((kind == 2) & (chk == c)).any())]
                Qw = rows_kv(torch.cat([Qst[c] for c in wc], 2), Hkv).float() if wc else None
                Qp = torch.cat([prs, Qw], 2) if Qw is not None else prs
                wq = torch.cat([torch.full((prs.shape[2],), 0.5 / prs.shape[2], device=DEV)] + ([torch.full((Qw.shape[2],), 0.5 / Qw.shape[2], device=DEV)] if Qw is not None else []))
                cap = max(1, (n2 + 1) // 2)
                if mode == 'S4': sel = list(range(0, n2, 2))[:cap]
                else:
                    order, gains = greedy(Kt, bt, Qp, wq, n2); m = nkeep(gains, cap); sel = sorted(order[:m])
                si = torch.tensor(sel, device=DEV); U, beta, fit = solve(Kt, Vt, bt, Qp, wq, Kt[:, :, si], args.lam)
                prn = medoids(prs.reshape(-1, prs.shape[2], prs.shape[3]), args.p).reshape(NL8, Hkv, args.p, -1).to(torch.bfloat16)
                bid = nblk[0]; nblk[0] += 1
                replace_slot(e0, e1, Kt[:, :, si], U, beta, dict(tok=tok[e0:e1][si], blk=bid))
                blocks[j:j + 2] = [dict(id=bid, c0=ba['c0'], c1=bb['c1'], m=len(sel), pr=prn)]; st['n_merge'] += 1
                sync(); st['solve_s'] += time.time() - t0
            assert cost() <= args.M + 1e-6 or len(blocks) < 2, cost()
            rc = chk[kind == 2]; lo_ = int(rc.min()) if len(rc) else k
            for c in [c for c in Qst if c < lo_]: Qst.pop(c)
        st['max_qstore'] = max(st['max_qstore'], len(Qst))
    meta = dict(kind=kind, chk=chk, blk=blk, tok=tok)
    return cache, meta, B, blocks, G, st, BANK
def cpu_full(v):
    Vd = Vid(v, all_frames=True); assert Vd.nC == need[v], (Vd.nC, need[v]); Bc = build_inp(Vd.arr, list(range(Vd.nC)), Vd.nC); Vd.arr = None; return Bc
def gpuS(Bc): S = build_gpu(Bc); S['ks'] = Bc['ks']; return S
pre_q, post_q = qprefix()
def readout(Kb, Vb, bb, Q, Ks, Vs, beta):
    """block-local read-out error for one layer under real queries Q (Hq, L, D): rel error (all tokens), mean |dlogZ|."""
    rep = Q.shape[0] // Kb.shape[0]; sc = 1.0 / math.sqrt(Kb.shape[-1]); num = den = dz = 0.0
    for g in range(Kb.shape[0]):
        q = Q[g * rep:(g + 1) * rep].float(); Sb = q @ Kb[g].float().T * sc + (bb[g][None, None] if bb is not None else 0)
        O = torch.softmax(Sb, -1) @ Vb[g].float(); Z = torch.logsumexp(Sb, -1)
        s2 = q @ Ks[g].float().T * sc + (beta[g][None, None] if beta is not None else 0); O2 = torch.softmax(s2, -1) @ Vs[g].float(); Z2 = torch.logsumexp(s2, -1)
        num += float(((O2 - O) ** 2).sum()); den += float((O ** 2).sum()); dz += float((Z2 - Z).abs().mean())
    return math.sqrt(num / den), dz / Kb.shape[0]
def massinfo(cache, B, meta, Q):
    """per layer: mean over question tokens and query heads of the attention share (context keys only) on old memory entries,
    the recent raw window and the prompt prefix."""
    kd = meta['kind']; masks = dict(old=(kd == 1) | (kd == 4), recent=kd == 2, prefix=kd == 0); out = []
    for li in FULL:
        K = cache.layers[li].keys[0]; b = B[li]; q = Q[li].float(); rep = q.shape[0] // K.shape[0]; sc = 1.0 / math.sqrt(K.shape[-1]); acc = {n: 0.0 for n in masks}
        for g in range(K.shape[0]):
            s_ = q[g * rep:(g + 1) * rep] @ K[g].float().T * sc + b[g][None, None]; a_ = torch.softmax(s_, -1)
            for n, mk in masks.items(): acc[n] += float(a_[:, :, mk].sum(-1).mean())
        out.append({n: round(v / K.shape[0], 4) for n, v in acc.items()})
    return out
# ---------------- main ----------------
print('video', V0, 'nC', need[V0], 'donor', DON, 'modes', args.modes, 'GPU', GPU, flush=True)
modes = [m for m in args.modes.split(',') if m not in SDONE]
EVK = {i: evchunks(QALL[i], need[V0]) for i in QIDS}
stop = args.stop or None
if stop:   # smoke: keep the stream short but include at least one question's evidence
    stop = max(stop, min(EVK[i][-1] for i in QIDS) + 40); stop = min(stop, need[V0])
nC = stop or need[V0]
diagq = [i for i in QIDS if EVK[i][-1] < nC - args.after - 1 and len(EVK[i]) <= 120]
bank = bank_ch = None
if 'S6' in modes:
    t0 = time.time(); bank_ch = list(range(30, 30 + args.nbank * args.after)); Vd = Vid(DON); ks = list(range(bank_ch[-1] + 1))
    Bd = build_inp(Vd.frames(ks), ks, need[DON]); Sd = gpuS(Bd); del Bd
    sv = dict(VCC); VCC.clear()
    _, _, _, _, _, _, BANK = stream(Sd, 'bank', int(SIDX[DON]), stop=len(ks), bank_ch=set(bank_ch))
    VCC.clear(); VCC.update(sv); bank = {c: BANK[c] for c in bank_ch}; del Sd; torch.cuda.empty_cache()
    print('donor bank', DON, 'chunks', len(bank), 's', round(time.time() - t0, 1), flush=True)
t0 = time.time(); Bc = cpu_full(V0); S = gpuS(Bc); del Bc; print('decode s', round(time.time() - t0, 1), flush=True)
mp = maxpos(S, nC - 1); REF = {}
for mode in modes:
    t0 = time.time(); bm = mode in ('S4', 'S5')
    grab = set()
    for i in diagq:
        e = EVK[i]; grab |= set(range(max(0, e[0] - 32), min(nC, e[-1] + 33))) if bm else set(e)
    if mode == 'F':   # full KV reference (block prefill as m38lib); last 9 chunks counted as the recent window
        cache, _ = prefill(S, block=48); Nf = cache.layers[FULL[0]].keys.shape[2]; kd = torch.ones(Nf, dtype=torch.int8, device=DEV); kd[:S['P']] = 0; kd[S['spans'][nC - args.after][0]:] = 2
        meta = dict(kind=kd, chk=torch.full((Nf,), -3, dtype=torch.long, device=DEV), blk=torch.full((Nf,), -1, dtype=torch.long, device=DEV), tok=torch.arange(Nf, device=DEV))
        Hkv_ = cache.layers[FULL[0]].keys.shape[1]; B = {li: torch.zeros(Hkv_, Nf, device=DEV) for li in FULL}; blocks = []; G = {}
        st = dict(solve_s=0.0, vis_s=0.0, n_solve=0, n_merge=0, m_new=[], fit_rel=[], fit_dz=[], max_qstore=0); sync(); ts = time.time() - t0; diagq_save = diagq; diagq = []
    else:
        cache, meta, B, blocks, G, st, _ = stream(S, mode, int(SIDX[V0]), grab=grab, stop=stop, bank=bank, bank_ch=bank_ch); sync(); ts = time.time() - t0
    nE = cache.layers[FULL[0]].keys.shape[2]
    if args.stop and mode in ('S1', 'S2nosolve'):
        kvc = {li: (cache.layers[li].keys.cpu(), cache.layers[li].values.cpu()) for li in FULL}
        if mode == 'S1': REF['kv'] = kvc; REF['meta'] = {k_: v_.cpu() for k_, v_ in meta.items()}
        else:
            same = all(torch.equal(REF['kv'][li][0], kvc[li][0]) and torch.equal(REF['kv'][li][1], kvc[li][1]) for li in FULL) and all(torch.equal(REF['meta'][k_], meta[k_].cpu()) for k_ in REF['meta'])
            print('BITCHECK S2nosolve == S1 final cache and metadata:', same, 'bias all zero:', all(float(B[li].abs().max()) == 0 for li in FULL), flush=True)
    Bans = {li: B[li] for li in FULL}; nq_ = 0
    for i in QIDS:
        if i in DONE[mode]: continue
        x = QALL[i]; sid = suffix(x, post_q); lg, Q = ans(cache, mp, sid, bias=Bans, capq=True); diag = None; mass = massinfo(cache, B, meta, Q)
        if i in diagq:
            e = EVK[i]
            if bm:
                ov = [b_ for b_ in blocks if b_['c1'] >= e[0] and b_['c0'] <= e[-1]]; ix = torch.cat([(meta['blk'] == b_['id']).nonzero().squeeze(1) for b_ in ov]) if ov else torch.zeros(0, dtype=torch.long, device=DEV)
                raw = ((meta['kind'] == 2) & (meta['chk'] >= e[0]) & (meta['chk'] <= e[-1])).nonzero().squeeze(1); ix = torch.cat([ix, raw]).sort().values
                span = list(range(min([b_['c0'] for b_ in ov] + e[:1]), max([b_['c1'] for b_ in ov] + e[-1:]) + 1))
            else:
                ix = torch.isin(meta['chk'], torch.tensor(e, device=DEV)).nonzero().squeeze(1); span = e
            if len(ix) and all(c in G for c in span):
                rr = []
                for j, li in enumerate(FULL):
                    Kb = torch.cat([G[c][j][0][0] for c in span], 1).to(DEV); Vb = torch.cat([G[c][j][1][0] for c in span], 1).to(DEV)
                    K, Vv = cache.layers[li].keys[0][:, ix], cache.layers[li].values[0][:, ix]; bb = B[li][:, ix]
                    rr.append(readout(Kb, Vb, None, Q[li], K, Vv, bb))
                diag = dict(rel=[round(a_, 4) for a_, _ in rr], dz=[round(b_, 3) for _, b_ in rr], n_ent=int(len(ix)), span=[span[0], span[-1]])
            else: diag = dict(n_ent=int(len(ix)), span=[span[0], span[-1]], grabbed=all(c in G for c in span))
        fo.write(json.dumps(dict(mode=mode, id=i, video=V0, gt=x['gt'], task=x['task'], lg=R4(lg), diag=diag, mass=mass)) + '\n'); nq_ += 1
    fo.flush(); ta = time.time() - t0 - ts
    srow = dict(kind='stream', mode=mode, video=V0, nC=nC, gpu=GPU, sec_stream=round(ts, 1), sec_answer=round(ta, 1), sec_solve=round(st['solve_s'], 1), sec_vis=round(st['vis_s'], 1),
                n_solve=st['n_solve'], n_merge=st['n_merge'], n_entries=nE, n_blocks=len(blocks), m_new_mean=float(np.mean(st['m_new'])) if st['m_new'] else None,
                fit_rel_med=float(np.nanmedian(st['fit_rel'])) if st['fit_rel'] else None, fit_dz_med=float(np.median(st['fit_dz'])) if st['fit_dz'] else None,
                max_qstore_chunks=st['max_qstore'], span_max=max([b_['c1'] - b_['c0'] + 1 for b_ in blocks]) if blocks else None, n_q=nq_)
    if bm: srow['cost_final'] = round(S['P'] + int((meta['kind'] == 2).sum()) + sum(b_['m'] for b_ in blocks) * (1 + 8 / 4096) + len(blocks) * args.p / 2, 1)
    fo.write(json.dumps(srow) + '\n'); fo.flush(); print('STREAM', json.dumps(srow), flush=True)
    if mode == 'F': diagq = diagq_save
    del cache, meta, B, blocks, G, Bans; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
