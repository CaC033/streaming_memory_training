"""ovo-55 (2026-11-04): ideation run 17 card 1, first test (least-squares surrogate values only).
On ovo-51's store A stream (same code, same seeds), only the evidence block is changed. For each full-attention layer and KV head,
keys = keys of entries store A actually kept in the block (or the same number at uniform positions); values and one mass bias per entry
are solved so that probe queries reading these entries give the same attention output and the same block log-mass as reading the
whole block as written at stream time. Probes never see the question: (a) queries of all tokens of the ~9 s of chunks after the block,
(b) queries of NQB LVBench questions from other videos, run on this video's store A cache. All read-outs use one manual attention kernel
(bias 0 where none) and one concatenation order: entries before the block + block entries of the condition + entries after."""
import os, sys, json, time, math, argparse, random
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--perq', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--smoke_video', default='')
ap.add_argument('--M', type=int, default=8192); ap.add_argument('--recent', type=int, default=1024); ap.add_argument('--nq', type=int, default=128)
ap.add_argument('--seed_index', default='r47_seed_index.json'); ap.add_argument('--after', type=int, default=9); ap.add_argument('--nqb', type=int, default=16)
ap.add_argument('--lam', type=float, default=1e-2)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m38lib import *
import torch, numpy as np, torch.nn.functional as Fn, csv
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
OUT = os.path.abspath(args.out); OD = os.path.dirname(OUT); DKV = f'{OD}/donorkv'; os.makedirs(DKV, exist_ok=True)
SEL = json.load(open(args.qsel)); QS = {int(k): v for k, v in SEL['q'].items()}; VALL = SEL['videos']; SIDX = json.load(open(args.seed_index))
ROLE = {int(r['id']): r['role'] for r in csv.DictReader(open(args.perq))}
QS_ALL = dict(QS); QS = {i: v for i, v in QS.items() if ROLE.get(i) in ('lost', 'control')}   # only the 47 + 47 study questions
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
if args.smoke:
    v0 = args.smoke_video or sorted(VALL, key=lambda v: need[v])[0]; vids = [v0]; _o = sorted(VALL, key=lambda v: need[v]); DONOR = {v0: _o[1] if _o[0] == v0 else _o[0]}
else:
    vids = assign[args.part]; DONOR = {v: vids[(j - 1) % len(vids)] for j, v in enumerate(vids)}
qof = lambda v: sorted(i for i in QS if QALL[i]['video_rel'] == v)
qall_of = lambda v: sorted(i for i in QS_ALL if QALL[i]['video_rel'] == v)
DONE = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: DONE.add(json.loads(l)['id'])
        except Exception: pass
fo = open(OUT, 'a')
def R4(t): return [round(float(u), 4) for u in t]
# ---------------- manual attention for full-attention layers (with optional per-key bias) ----------------
_FA = ALL_ATTENTION_FUNCTIONS['flash_attention_2']
BIAS = {'on': False, 'b': {}}
def _att(module, q, k, v, *a, **kw):
    if not BIAS['on']: return _FA(module, q, k, v, *a, **kw)
    scaling = kw['scaling']
    li = module.layer_idx; L = q.shape[2]; N = k.shape[2]; rep = q.shape[1] // k.shape[1]; b = BIAS['b'].get(li)
    out = torch.empty(q.shape[0], L, q.shape[1], q.shape[3], dtype=q.dtype, device=q.device)
    causal = torch.arange(N, device=q.device)[None] > (N - L + torch.arange(L, device=q.device))[:, None]
    for g in range(k.shape[1]):
        s = (q[0, g * rep:(g + 1) * rep].float() @ k[0, g].float().T) * scaling
        if b is not None: s[:, :, :b.shape[1]] += b[g][None, None]
        s.masked_fill_(causal[None], float('-inf')); a = torch.softmax(s, -1); del s
        out[0, :, g * rep:(g + 1) * rep] = (a @ v[0, g].float()).transpose(0, 1).to(q.dtype); del a
    return out, None
ALL_ATTENTION_FUNCTIONS['flash_attention_2'] = _att
def qproj(h, li, pos):
    A = lm.layers[li].self_attn; L = h.shape[0]
    q, _ = torch.chunk(A.q_proj(h).view(L, -1, A.head_dim * 2), 2, dim=-1)
    q = A.q_norm(q).transpose(0, 1)[None]; cos, sin = lm.rotary_emb(h[None], pos); q, _ = apply_rotary_pos_emb(q, q, cos, sin)
    return q[0]          # (Hq, L, D)
@torch.no_grad()
def ans(cache, mp, sid, kv=None, bias=None, capq=False, flash=False):
    st = lin_states(cache); orig = kv_of(cache)
    if kv is not None: set_kv(cache, kv)
    BIAS['on'] = not flash; BIAS['b'] = bias or {}; CAP['on'] = capq; CAP['H'] = {}
    try:
        L = len(sid); e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        lg = lscore(out.last_hidden_state[0, -1]).cpu()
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
def randspans(x, evk, nC, nd=2):
    n = len(evk); rg = random.Random(int(x['id']) * 7919 + 1)
    ok = [s for s in range(0, nC - n - 15) if s + n <= evk[0] - 30 or s >= evk[-1] + 31]
    return [list(range(s, s + n)) for s in rg.sample(ok, nd)]
def donorspan(i, n, d):
    hi = max(31, min(600, need[d] - n - 15)); s = random.Random(int(i) * 7919 + 5).randrange(30, hi); return list(range(s, s + n))
@torch.no_grad()
def stream_A(S, grab, seed, probe_ch=(), stop=None):
    """store A stream: identical to mech51.stream_A (no extra torch RNG use). Extra: copies the KV each grabbed chunk wrote, and the
    queries (all tokens, 8 full layers) of probe chunks. stop: stream only chunks < stop (donor pre-pass)."""
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; ids = S['ids']; WN = args.recent
    cache = fwd(S, 0, P, None)
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
    score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
    isv = torch.zeros(P, dtype=torch.bool, device=DEV); tok = torch.arange(P, device=DEV); H23 = {}; G = {}; PQ = {}
    for k in range(nC if stop is None else min(stop, nC)):
        a, b = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        if k in grab: G[k] = [(cache.layers[li].keys[:, :, -L:].cpu(), cache.layers[li].values[:, :, -L:].cpu()) for li in FULL]
        kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
        use = torch.cat([use, torch.zeros(L, device=DEV)]); isv = torch.cat([isv, ids[a:b] == VTOK]); tok = torch.cat([tok, torch.arange(a, b, device=DEV)])
        H = CAP['H']; H23[k] = H[23][ids[a:b] == VTOK].clone(); tot = 0
        if k in probe_ch: PQ[k] = torch.stack([qproj(H[li], li, S['pos'][:, :, a:b]) for li in FULL]).cpu()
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
    return cache, dict(kind=kind, chk=chk, cnt=cnt, isv=isv, tok=tok), G, PQ
def cpu_full(v):
    V = Vid(v, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return Bc
def gpuS(Bc):
    S = build_gpu(Bc); S['ks'] = Bc['ks']; return S
pre_q, post_q = qprefix()
def blockkv(G, ks): return [(torch.cat([G[k][j][0] for k in ks], 2)[0].to(DEV), torch.cat([G[k][j][1] for k in ks], 2)[0].to(DEV)) for j in range(len(FULL))]
# ---------------- the solve ----------------
def solve(KVb, PQs, Ksel, lam):
    """all 8 layers x 4 KV heads solved jointly (the problems are independent; one LBFGS over all biases).
    KVb: list per layer (Kb (Hkv, nb, D), Vb); PQs: list per layer (Qp (Hq, np, D) fp32, wq (np,)); Ksel: list per layer (Hkv, m, D).
    For each (layer, head): bias beta fits the block log-mass of the probes, then values U by ridge least squares (toward the block mean
    value) fit the block-normalised read-out. returns list per layer (U (Hkv, m, D) bf16, beta (Hkv, m) fp32), fit per layer."""
    Zs, Os, S2s, Ws, U0s = [], [], [], [], []
    for j in range(len(FULL)):
        Kb, Vb = KVb[j]; Qp, wq = PQs[j]; Hkv, nb, D = Kb.shape; rep = Qp.shape[0] // Hkv; sc = 1.0 / math.sqrt(D)
        Q = Qp.reshape(Hkv, rep * Qp.shape[1], D); w = wq.repeat(rep); w = w / w.sum()
        Sb = torch.bmm(Q, Kb.float().transpose(1, 2)) * sc; Zs.append(torch.logsumexp(Sb, -1)); Os.append(torch.bmm(torch.softmax(Sb, -1), Vb.float())); del Sb
        S2s.append(torch.bmm(Q, Ksel[j].float().transpose(1, 2)) * sc); Ws.append(w); U0s.append(Vb.float().mean(1, keepdim=True))
    Z = torch.stack(Zs); O = torch.stack(Os); S2 = torch.stack(S2s); w = torch.stack(Ws)[:, None]; U0 = torch.stack(U0s)   # (8,H,R) (8,H,R,D) (8,H,R,m) (8,1,R) (8,H,1,D)
    nL, Hkv, R, m = S2.shape; nb = KVb[0][0].shape[1]
    beta = torch.full((nL, Hkv, 1, m), math.log(nb / m), device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([beta], lr=1.0, max_iter=200, history_size=20, line_search_fn='strong_wolfe', tolerance_grad=1e-9, tolerance_change=1e-12)
    with torch.enable_grad():
        def clo():
            opt.zero_grad(); l = (w * (torch.logsumexp(S2 + beta, -1) - Z) ** 2).sum(); l.backward(); return l
        opt.step(clo)
    beta = beta.detach().clamp(-20, 30); Wt = torch.softmax(S2 + beta, -1); sw = w.sqrt()[..., None]
    Wr = Wt * sw; Or = O * sw; WtW = Wr.transpose(-1, -2) @ Wr; r = lam * WtW.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] + 1e-8
    U = torch.linalg.solve(WtW + r * torch.eye(m, device=DEV), Wr.transpose(-1, -2) @ Or + r * U0.expand(-1, -1, m, -1))
    O2 = Wt @ U; Z2 = torch.logsumexp(S2 + beta, -1)
    rel = (((O2 - O).norm(dim=-1) ** 2 * w).sum(-1).sqrt() / ((O.norm(dim=-1) ** 2 * w).sum(-1).sqrt()))      # (8, H)
    dz = (w * (Z2 - Z).abs()).sum(-1)
    out = [(U[j].to(torch.bfloat16), beta[j, :, 0]) for j in range(nL)]
    fits = [dict(rel=float(rel[j].mean()), dz=float(dz[j].mean())) for j in range(nL)]
    return out, fits
def readout(Kb, Vb, Q, Ks, Vs, beta):
    """block-local read-out error under real queries Q (Hq, L, D) for one layer: (rel error all tokens, rel error last token, mean |dlogZ|)."""
    rep = Q.shape[0] // Kb.shape[0]; sc = 1.0 / math.sqrt(Kb.shape[-1]); num = den = numl = denl = dz = 0.0
    for g in range(Kb.shape[0]):
        q = Q[g * rep:(g + 1) * rep].float(); Sb = q @ Kb[g].float().T * sc; O = torch.softmax(Sb, -1) @ Vb[g].float(); Z = torch.logsumexp(Sb, -1)
        s2 = q @ Ks[g].float().T * sc + (beta[g][None, None] if beta is not None else 0); O2 = torch.softmax(s2, -1) @ Vs[g].float(); Z2 = torch.logsumexp(s2, -1)
        num += float(((O2 - O) ** 2).sum()); den += float((O ** 2).sum()); numl += float(((O2 - O)[:, -1] ** 2).sum()); denl += float((O[:, -1] ** 2).sum()); dz += float((Z2 - Z).abs().mean())
    return math.sqrt(num / den), math.sqrt(numl / denl), dz / Kb.shape[0]
def fullout(K, V, b, Q):
    """whole-memory attention output (context keys only) for one layer: (Hq, L, D)."""
    rep = Q.shape[0] // K.shape[0]; sc = 1.0 / math.sqrt(K.shape[-1]); o = []
    for g in range(K.shape[0]):
        s = Q[g * rep:(g + 1) * rep].float() @ K[g].float().T * sc
        if b is not None: s = s + b[g][None, None]
        o.append(torch.softmax(s, -1) @ V[g].float())
    return torch.cat(o)
def save_donor(i, kv):
    f = f'{DKV}/{i}.pt'; torch.save(kv, f + '.tmp'); os.replace(f + '.tmp', f)
def one_video(v, Bc, recipients):
    """recipients: {qid: donor span} of the next video's questions, grabbed from this video's stream and saved."""
    qs = [i for i in qof(v) if i not in DONE]
    t0 = time.time(); S = gpuS(Bc); nC = len(S['spans']); mp = maxpos(S, nC - 1); plan = {}
    for i in qs:
        x = QALL[i]; evk = evchunks(x, nC); plan[i] = (evk, randspans(x, evk, nC), list(range(evk[-1] + 1, min(nC, evk[-1] + 1 + args.after))))
    grab = set(k for evk, rs, pa in plan.values() for k in evk + rs[0] + rs[1]) | set(k for sp in recipients.values() for k in sp)
    probe_ch = set(k for evk, rs, pa in plan.values() for k in pa)
    cA, meta, G, PQ = stream_A(S, grab, int(SIDX[v]), probe_ch); tA = time.time() - t0
    for i, sp in recipients.items(): save_donor(i, [(torch.cat([G[k][j][0] for k in sp], 2), torch.cat([G[k][j][1] for k in sp], 2)) for j in range(len(FULL))])
    chk = meta['chk']; assert bool((chk[1:] >= chk[:-1]).all()), 'entries not in chunk order'
    kvA = kv_of(cA); N = len(chk)
    # probes (b): NQB questions of other videos (one per video), run on this video's store A cache
    others = sorted(set(VALL) - {v}); rg = random.Random(int(SIDX[v]) * 31 + 11); ov = rg.sample(others, min(args.nqb, len(others)))
    pb_ids = [rg.choice(qall_of(u)) for u in ov]; PB = {li: [] for li in FULL}
    for j2 in pb_ids:
        _, Q = ans(cA, mp, suffix(QALL[j2], post_q), capq=True)
        for li in FULL: PB[li].append(Q[li].float())
    PB = {li: torch.cat(PB[li], 1) for li in FULL}
    tP = time.time() - t0 - tA
    for i in qs:
        t1 = time.time(); x = QALL[i]; assert len(x['options']) == 4; sid = suffix(x, post_q); evk, rs, pa = plan[i]
        p0 = int(torch.searchsorted(chk, evk[0], right=False)); p1 = int(torch.searchsorted(chk, evk[-1], right=True)); m = p1 - p0
        assert bool((meta['kind'][p0:p1] == 1).all()), 'evidence entries not old stored entries'
        btok = torch.cat([torch.arange(*S['spans'][k], device=DEV) for k in evk]); nb = len(btok)
        loc = torch.searchsorted(btok, meta['tok'][p0:p1]); assert bool((btok[loc] == meta['tok'][p0:p1]).all())
        KVe = blockkv(G, evk)
        for j, li in enumerate(FULL):
            assert torch.equal(KVe[j][0][:, loc], kvA[li][0][0, :, p0:p1]) and torch.equal(KVe[j][1][:, loc], kvA[li][1][0, :, p0:p1]), 'kept KV != written KV'
        uni = torch.tensor([int(round(u)) for u in np.linspace(0, nb - 1, m + 2)[1:-1]], dtype=torch.long, device=DEV) if m > 0 else loc
        # probes (a): all tokens of the chunks after the block; equal total weight for (a) and (b)
        PA = {li: torch.cat([PQ[k][j].to(DEV).float() for k in pa], 1) if pa else None for j, li in enumerate(FULL)}
        def probes(which):
            out = []
            for li in FULL:
                parts, ws = [], []
                if 'a' in which and PA[li] is not None: na = PA[li].shape[1]; parts.append(PA[li]); ws.append(torch.full((na,), 1.0 / na, device=DEV))
                if 'b' in which: nbq = PB[li].shape[1]; parts.append(PB[li]); ws.append(torch.full((nbq,), 1.0 / nbq, device=DEV))
                out.append((torch.cat(parts, 1), torch.cat(ws)))
            return out
        def mk(entries_k, entries_v, beta):
            """cache kv + bias with the block slot [p0, p1) replaced by the given entries (per layer (Hkv, n, D))."""
            kv, bias = {}, {}
            for j, li in enumerate(FULL):
                K, V = kvA[li]
                kv[li] = (torch.cat([K[:, :, :p0], entries_k[j][None].to(K.dtype), K[:, :, p1:]], 2), torch.cat([V[:, :, :p0], entries_v[j][None].to(V.dtype), V[:, :, p1:]], 2))
                bb = torch.zeros(K.shape[1], kv[li][0].shape[2], device=DEV)
                if beta is not None: bb[:, p0:p0 + entries_k[j].shape[1]] = beta[j]
                bias[li] = bb
            return kv, bias
        conds, fits = {}, {}
        lgAf, _ = ans(cA, mp, sid, flash=True); conds['A flash'] = R4(lgAf)
        own = mk([kvA[li][0][0, :, p0:p1] for li in FULL], [kvA[li][1][0, :, p0:p1] for li in FULL], None)
        lg, Qr = ans(cA, mp, sid, kv=own[0], bias=own[1], capq=True); conds['A'] = R4(lg)
        full = mk([KVe[j][0] for j in range(len(FULL))], [KVe[j][1] for j in range(len(FULL))], None)
        conds['full block'] = R4(ans(cA, mp, sid, kv=full[0], bias=full[1])[0])
        diag = {}
        if m > 0:
            KsA = [KVe[j][0][:, loc] for j in range(len(FULL))]; KsU = [KVe[j][0][:, uni] for j in range(len(FULL))]
            P_ab, P_a, P_b = probes('ab'), (probes('a') if pa else None), probes('b')
            tgt = {'ev': KVe, 'rand0': blockkv(G, rs[0]), 'rand1': blockkv(G, rs[1])}
            df = f'{DKV}/{i}.pt'
            if os.path.exists(df): tgt['donor'] = [(K[0].to(DEV), V[0].to(DEV)) for K, V in torch.load(df)]
            spec = [('surrogate A positions', 'ev', KsA, P_ab), ('surrogate A positions probes a', 'ev', KsA, P_a), ('surrogate A positions probes b', 'ev', KsA, P_b),
                    ('surrogate uniform positions', 'ev', KsU, P_ab), ('shuffled rand0 at evidence', 'rand0', KsA, P_ab), ('shuffled rand1 at evidence', 'rand1', KsA, P_ab),
                    ('other video at evidence', 'donor', KsA, P_ab)]
            SOL = {}
            for name, t, Ks, Pp in spec:
                if Pp is None or t not in tgt: continue
                sol, ft = solve(tgt[t], Pp, Ks, args.lam); SOL[name] = (Ks, sol); fits[name] = ft
                kv, bias = mk(Ks, [s[0] for s in sol], [s[1] for s in sol]); conds[name] = R4(ans(cA, mp, sid, kv=kv, bias=bias)[0])
            if args.smoke:   # held-out probe check of the ridge weight (probe rows split even / odd); never uses the question's queries
                for lam in (1e-3, 1e-2, 1e-1, 1.0):
                    tr = [(Q[:, 0::2], w[0::2]) for Q, w in P_ab]; te = [(Q[:, 1::2], w[1::2]) for Q, w in P_ab]; sol, _ = solve(KVe, tr, KsA, lam); e = []
                    for j in range(len(FULL)):
                        Q = te[j][0]; e.append(readout(KVe[j][0], KVe[j][1], Q, KsA[j], sol[j][0], sol[j][1])[0])
                    print('  LAMCHECK q', i, 'lam', lam, 'held-out probe rel err', round(float(np.mean(e)), 4), flush=True)
            # diagnostics with the question's own queries (after the fact only)
            ref = full[0]
            for name, Ks, Vs, bt in [('A', KsA, [KVe[j][1][:, loc] for j in range(len(FULL))], None)] + [(n_, SOL[n_][0], [s[0] for s in SOL[n_][1]], [s[1] for s in SOL[n_][1]]) for n_ in SOL]:
                rr = [readout(KVe[j][0], KVe[j][1], Qr[li], Ks[j], Vs[j], None if bt is None else bt[j]) for j, li in enumerate(FULL)]
                d = dict(rel=[round(a, 4) for a, _, _ in rr], rel_last=[round(b, 4) for _, b, _ in rr], dz=[round(c, 3) for _, _, c in rr])
                if name in ('A', 'surrogate A positions', 'surrogate uniform positions'):
                    kv, bias = mk(Ks, Vs, bt) if bt is not None else own
                    fe = []
                    for j, li in enumerate(FULL):
                        o_ref = fullout(ref[li][0][0], ref[li][1][0], None, Qr[li]); o_c = fullout(kv[li][0][0], kv[li][1][0], bias[li], Qr[li])
                        fe.append(round(float((o_c - o_ref).norm() / o_ref.norm()), 4))
                    d['whole_memory_rel'] = fe
                diag[name] = d
        row = dict(id=i, video=v, role=ROLE.get(i), grp=QS[i]['grp'], task=QS[i]['task'], gt=x['gt'], nC=nC, evk=[evk[0], evk[-1]], rs=[[r[0], r[-1]] for r in rs],
                   donor=DONOR.get(v), donor_ok=os.path.exists(f'{DKV}/{i}.pt'), n_block=nb, m=m, n_probe_a=int(PA[FULL[0]].shape[1]) if pa else 0, n_probe_b=int(PB[FULL[0]].shape[1]),
                   probe_b_ids=pb_ids, nA=N, conds=conds, fits=fits, diag=diag, sec_stream=round(tA, 1), sec_probe_b=round(tP, 1), sec_q=round(time.time() - t1, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush()
        print('  q', i, row['role'], 'm', m, 'nb', nb, {k: int(np.argmax(c)) == x['gt'] for k, c in conds.items()}, 'sec', row['sec_q'], flush=True)
        del KVe; torch.cuda.empty_cache()
    print(v, 'chunks', nC, 'stream s', round(tA, 1), 'total s', round(time.time() - t0, 1), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    del cA, S, G, PQ, kvA; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
def donor_pre(d, recipients):
    """partial stream of donor video d (chunks < max span end) to save the donor spans of recipients."""
    t0 = time.time(); Bc = cpu_full(d); S = gpuS(Bc); del Bc; stop = max(sp[-1] for sp in recipients.values()) + 1
    _, _, G, _ = stream_A(S, set(k for sp in recipients.values() for k in sp), int(SIDX[d]), stop=stop)
    for i, sp in recipients.items(): save_donor(i, [(torch.cat([G[k][j][0] for k in sp], 2), torch.cat([G[k][j][1] for k in sp], 2)) for j in range(len(FULL))])
    del S, G; torch.cuda.empty_cache(); print('donor pre-pass', d, 'stop', stop, 'q', len(recipients), 's', round(time.time() - t0, 1), flush=True)
def recip(v):
    return {i: donorspan(i, len(evchunks(QALL[i], need[v])), DONOR[v]) for i in qof(v)}
print('part', args.part, 'videos', vids, 'donors', DONOR, flush=True)
from concurrent.futures import ThreadPoolExecutor
if args.smoke:
    v = vids[0]; QS = {i: QS[i] for i in qof(v)[:args.smoke]}
todo = [v for v in vids if [i for i in qof(v) if i not in DONE]]
if todo:
    v0 = vids[0] if args.smoke else todo[0]
    miss = {i: sp for i, sp in recip(v0).items() if i not in DONE and not os.path.exists(f'{DKV}/{i}.pt')}
    if miss: donor_pre(DONOR[v0], miss)
    EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(cpu_full, todo[0])}
    for j, v in enumerate(todo):
        Bc = fut.pop(v).result()
        if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(cpu_full, todo[j + 1])
        nxt = vids[vids.index(v) + 1] if (not args.smoke and vids.index(v) + 1 < len(vids)) else None
        rec = {i: sp for i, sp in recip(nxt).items() if not os.path.exists(f'{DKV}/{i}.pt')} if nxt else {}
        one_video(v, Bc, rec); del Bc
print('ALL_DONE', flush=True)
