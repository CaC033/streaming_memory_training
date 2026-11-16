"""Bounded streaming KV stores (ported from experiments/ovo_bench/m70.py; logic unchanged, globals turned into arguments).

Cache layout at every full-attention layer: [prompt prefix P | old store entries | recent window (chunk granularity)].
Later-use score of a token = attention it receives from nq sampled queries of each new chunk while it sits in the recent window,
summed over the 8 full-attention layers; frozen when the token leaves the recent window.

stream_A        detail store A: one shared entry set for all layers and heads. Visual tokens of an evicted chunk are grouped by
                layer-23-input cosine > 0.7; each group keeps its highest-later-use member (score = group sum, count = group size).
                Grouping is lazy (a chunk stays whole until the cache exceeds M). Returns per-chunk entry counts n1, nr1.
stream_layers   per-(layer, KV head) retention: each cell keeps its own old tokens by its own later-use, no grouping. The old
                capacity of layer j after chunk k is factor[j] * (n1[k] - P - n_recent), i.e. matched to store A's entry count.
                FAC modes: B0 all layers 1 (even split); B1 layers 3/7/11/15 x2, layers 19-31 x0 (late layers keep only prefix + recent;
                same total entries as B0; current best, ovo-70); B2 early x1, late x0 (~0.56x bytes); B3 all x2 (~2x bytes).
"""
import math, torch, torch.nn.functional as Fn
from .backbone import FULL, VTOK, DEV, CAP, fwd, queries

def att_(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def group(X, tau=0.7):
    X = Fn.normalize(X.float(), dim=-1); S_ = (X @ X.T) > tau; free = torch.ones(len(X), dtype=torch.bool, device=DEV); out = []
    while free.any():
        i = int(free.nonzero()[0]); mem = free & S_[i]; mem[i] = True; out.append(mem.nonzero().squeeze(1)); free &= ~mem
    return out

@torch.no_grad()
def stream_A(S, seed, M=8192, recent=1024, nq=128, ncs=None):
    """detail store A over the first ncs chunks (all if None). Returns cache, meta(kind, chk, cnt, isv, tok), cpu visual features, n1, nr1.
    kind: 0 prefix, 1 store representative, 2 recent, 4 pending (evicted chunk kept whole until grouping)."""
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; ids = S['ids']; WN = recent
    cache = fwd(S, 0, P, None)
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
    score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
    isv = torch.zeros(P, dtype=torch.bool, device=DEV); tok = torch.arange(P, device=DEV); H23 = {}; VCc = {}; n1 = []; nr1 = []
    for k in range(nC if ncs is None else ncs):
        a, b = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; VCc[k] = S['VC'].pop(k).cpu(); L = b - a
        kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
        use = torch.cat([use, torch.zeros(L, device=DEV)]); isv = torch.cat([isv, ids[a:b] == VTOK]); tok = torch.cat([tok, torch.arange(a, b, device=DEV)])
        H = CAP['H']; H23[k] = H[23][ids[a:b] == VTOK].clone(); tot = 0
        for li in FULL: tot = tot + att_(queries(H, li, S['pos'][:, :, a:b], n=nq), cache.layers[li].keys).sum((0, 1))
        use += tot * ((kind == 2) & (chk != k)).float()
        keep = torch.ones(len(kind), dtype=torch.bool, device=DEV)
        while True:
            rec = kind == 2; rchunks = torch.unique(chk[rec])
            if int(rec.sum()) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); m = rec & (chk == kk); kind[m] = 4; score[m] = use[m]
        while int(keep.sum()) > M and bool((kind == 4).any()):
            kk = int(chk[kind == 4].min()); m = (kind == 4) & (chk == kk)
            mi = m.nonzero().squeeze(1); lv = mi[isv[mi]]; uv = use[lv]; Hk = H23.pop(kk); Gr = group(Hk)
            kind[m] = 3; keep[mi] = False
            for g in Gr:
                r = lv[g[uv[g].argmax()]]; kind[r] = 1; keep[r] = True; cnt[r] = len(g); score[r] = uv[g].sum()
        cap_ = max(0, M - P - int((kind == 2).sum()) - int(((kind == 4) & keep).sum())); stm = (kind == 1) & keep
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
        assert len(kind) <= M
        n1.append(len(kind)); nr1.append(int((kind == 2).sum()))
    return cache, dict(kind=kind, chk=chk, cnt=cnt, isv=isv, tok=tok), VCc, n1, nr1

FAC = {'B0': [1] * 8, 'B1': [2] * 4 + [0] * 4, 'B2': [1] * 4 + [0] * 4, 'B3': [2] * 8}

@torch.no_grad()
def stream_layers(S, fac, seed, VCc, n1, nr1, recent=1024, nq=128, ncs=None, on_evict=None, select_old=None):
    """per-cell streams with per-layer old-capacity factors fac (list of 8, or a FAC key). Cache per layer = [prefix | old_j | recent].
    Returns cache, per-layer token ids [(NKV, N_j)], stats. Needs n1/nr1/VCc from stream_A on the same video.
    An optional observer sees pre-eviction candidates. An optional selector returns kept columns and their scores."""
    if isinstance(fac, str): fac = FAC[fac]
    torch.manual_seed(seed)
    nC = len(S['spans']) if ncs is None else ncs; P = S['P']; WN = recent; NL8 = len(FULL)
    cache = fwd(S, 0, P, None); NKV = cache.layers[FULL[0]].keys.shape[1]
    otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    deficit = [0] * NL8; mism = 0; nev = 0
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        mprev = rchk != k
        rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        mrec = torch.cat([torch.ones(len(mprev), dtype=torch.bool, device=DEV), torch.zeros(L, dtype=torch.bool, device=DEV)]); nm_ = int(mrec.sum())
        H = CAP['H']
        for j, li in enumerate(FULL):
            ruse[j] = torch.cat([ruse[j], torch.zeros(NKV, L, device=DEV)], 1)
            a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=nq), cache.layers[li].keys)    # (Hq, nq, N_j)
            if nm_:
                o = P + otok[j].shape[1]; ix = o + mrec.nonzero().squeeze(1)
                ruse[j][:, mrec] += a_[:, :, ix].sum(1).view(NKV, -1, nm_).sum(1)
            del a_
        while True:   # same recent-window rule as stream_A
            rchunks = torch.unique(rchk)
            if len(rtok) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); nf = int((rchk == kk).sum()); assert bool((rchk[:nf] == kk).all())
            for j in range(NL8):
                otok[j] = torch.cat([otok[j], rtok[:nf][None].expand(NKV, -1)], 1); oscr[j] = torch.cat([oscr[j], ruse[j][:, :nf]], 1); ruse[j] = ruse[j][:, nf:]
            rtok = rtok[nf:]; rchk = rchk[nf:]
        nrec = len(rtok); mism += int(nrec != nr1[k]); base = max(0, n1[k] - P - nrec)
        for j, li in enumerate(FULL):
            cap = fac[j] * base; no = otok[j].shape[1]
            if no > cap:
                ki = oscr[j].topk(cap, dim=1).indices.sort(1).values if cap > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV)
                Lr = cache.layers[li]; N_ = Lr.keys.shape[2]
                if on_evict is not None:
                    on_evict(k, li, otok[j], oscr[j], Lr.keys[:, :, P:P + no], ki)
                if select_old is not None and cap > 0:
                    ki, next_scores = select_old(otok[j], oscr[j], Lr.keys[:, :, P:P + no], ki)
                else:
                    next_scores = oscr[j].gather(1, ki)
                full = torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), ki + P, torch.arange(P + no, N_, device=DEV)[None].expand(NKV, -1)], 1)
                ix = full[None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
                otok[j] = otok[j].gather(1, ki); oscr[j] = next_scores; nev += 1
            else: deficit[j] += cap - no
            assert cache.layers[li].keys.shape[2] == P + otok[j].shape[1] + nrec
    toks = [torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), otok[j], rtok[None].expand(NKV, -1)], 1) for j in range(NL8)]
    for t in toks: assert bool((t[:, 1:] > t[:, :-1]).all())
    return cache, toks, dict(n_old_per_layer=[int(t.shape[1]) for t in otok], n_entries_per_layer=[int(t.shape[1]) for t in toks],
                             entries_total=int(sum(t.shape[1] for t in toks)), recent_mismatch=mism, n_evict=nev, slack_final=[int(fac[j] * base - otok[j].shape[1]) for j in range(NL8)])

@torch.no_grad()
def prefill_full(S, VCc, block=48):
    """full KV (no eviction) by block prefill, reusing visual features VCc from stream_A."""
    P = S['P']; cache = fwd(S, 0, P, None); sp = S['spans']; n = len(sp)
    for i in range(0, n, block):
        ks = list(range(i, min(i + block, n)))
        for k in ks: S['VC'][k] = VCc[k].to(DEV)
        cache = fwd(S, sp[ks[0]][0], sp[ks[-1]][1], cache, ks)
        for k in ks: S['VC'].pop(k, None)
    assert cache.layers[FULL[0]].keys.shape[2] == sp[-1][1]
    return cache
