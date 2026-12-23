# ---- gemma-3: PR #14 two-pass read (bayes_kl_gated) on Gemma 4. Formulas and constants as in PR #14 / m174.py; the timeline is summed in float64 on the CPU, so
# repeated reads are reproducible. One frame = one second, so the store's frame index (C.ochk) is the second of every stored entry.
ALPHA, BMAX, RSM, DPOW, CRLO, CRHI, TSPAD, DLO, DHI = 0.05, 3.0, 6, 0.5, 1.2, 10.0, 20.0, 0.35, 0.70   # PR #14 QDenoiseConfig defaults, nothing tuned for Gemma
ARMS = ('raw', 'raw_nogate', 'sub', 'sub_ts', 'other')
def judge_layers():
    """PR #14 select_mid_depth_judge_layers over the layers that own a store: 1-based relative depth in [DLO, DHI]."""
    sel = [li for li in OWN_G if DLO <= (li + 1) / NLAY <= DHI]
    return sel if sel else [min(OWN_G[1:], key=lambda li: (abs((li + 1) / NLAY - 0.5), -li))]
JL = judge_layers()
def cr_scale(cr): return 0.0 if cr <= CRLO else max(0.0, min(1.0, math.log(cr / CRLO) / math.log(CRHI / CRLO)))
def suffix_parts(q, k):
    """token ids of the question suffix and the number of leading ids that are question + options (the rest but the last = instruction + chat template)."""
    sid = tok.encode(qtext(q, k) + SUF, add_special_tokens=False); cut = qtext(q, k).rindex("\nAnswer with the option's letter")
    ids = tok.encode(qtext(q, k)[:cut], add_special_tokens=False); n = len(ids); ok = n <= len(sid) - 2 and sid[:n - 1] == ids[:n - 1]
    return sid, max(1, min(n, len(sid) - 2)), ok
def probe(C, a, q, k):
    """pass 1 = the plain read of option order k with the question's attention to the store recorded at the judge layers, summed over the query heads of a KV head."""
    sid, cl, ok = suffix_parts(q, k); CAP['on'] = True; CAP['W'] = {}
    try: let = read(C, a, q, [k])[k]; st = {}
    finally: CAP['on'] = False
    for li in JL:
        S = C.ochk[OWN_G.index(li)].shape[1]; w = CAP['W'][li][0][:, :, P0:P0 + S].double(); assert w.shape[1] == len(sid), (w.shape, len(sid))
        NKV = C.bk[li].shape[1]; w = w.reshape(NKV, NH // NKV, len(sid), S).sum(1).cpu()
        st[li] = (0.5 * (w[:, :cl].amax(1) + w[:, -1]), w[:, cl:-1].mean(1))   # (content + last) / 2 and the template part, each (NKV, S)
    CAP['W'] = {}; return let, st, ok
def residual(pc, pt, sub):
    if not sub: return pc, None
    lam = ((pc * pt).sum(-1, keepdim=True) / ((pt * pt).sum(-1, keepdim=True) + 1e-12)).clamp_min(0.0); return (pc - lam * pt).clamp_min(0.0), [round(float(x), 3) for x in lam.view(-1)]
def timeline(C, st, nC, sub):
    """PR #14 build_paramfree_chunk_timeline: attention per second, density norm, KL layer weights, triangular smoothing (radius RSM seconds)."""
    dist, kls, lams = {}, {}, {}
    for li, (pc, pt) in st.items():
        r, lams[li] = residual(pc, pt, sub); ci = C.ochk[OWN_G.index(li)].cpu().reshape(-1)
        cs = torch.zeros(nC, dtype=torch.float64).index_add_(0, ci, r.reshape(-1)); cn = torch.zeros(nC, dtype=torch.float64).index_add_(0, ci, torch.ones(len(ci), dtype=torch.float64))
        x = cs / (cn.pow(DPOW) + 1.0); t = float(x.sum()); p = x / t if t > 1e-12 else torch.full((nC,), 1.0 / nC, dtype=torch.float64); nz = p > 0
        dist[li] = p; kls[li] = max(0.0, math.log(max(2, nC)) + float((p[nz] * p[nz].log()).sum()))
    ks = sum(v_ + 1e-8 for v_ in kls.values()); ch = sum((kls[li] + 1e-8) / ks * dist[li] for li in dist)
    off = torch.arange(-RSM, RSM + 1, dtype=torch.float64); ker = 1.0 - off.abs() / (RSM + 1); ker = ker / ker.sum()
    ch = torch.nn.functional.conv1d(torch.nn.functional.pad(ch.view(1, 1, nC), (RSM, RSM), mode='replicate'), ker.view(1, 1, -1)).view(nC).clamp_min(0.0)
    return ch, dict(kl={str(li): round(kls[li], 3) for li in kls}, lam={str(li): lams[li] for li in lams})
def make_bias(C, ch, scr, gated=True):
    """PR #14 build_bayes_logprior_bias. Every layer that owns a store gets its bias; a layer that reads another layer's K/V (29 / 35 / 41 read 23) gets the owner's."""
    out = {}; gs = []; mn = mx = 0.0
    for j, li in enumerate(OWN_G):
        o = C.ochk[j].cpu(); no = o.shape[1]
        if no <= 1 or scr <= 0: continue
        w = ch[o]; rs = w.sum(1, keepdim=True); pi = torch.where(rs > 1e-12, w / rs.clamp_min(1e-12), torch.full_like(w, 1.0 / no))
        kl = (math.log(no) + (pi * pi.clamp_min(1e-30).log()).sum(1, keepdim=True)).clamp_min(0.0); g = 1.0 - torch.exp(-kl) if gated else torch.ones_like(kl)
        b = scr * g * torch.log((1.0 - ALPHA) * pi * no + ALPHA).clamp(-BMAX, BMAX)
        gs.append(float(g.mean())); mn = min(mn, float(b.min())); mx = max(mx, float(b.max())); b = b.float().to(DEV)
        for r in READERS[li]: out[r] = (P0, b)
    return out, dict(g=round(sum(gs) / max(1, len(gs)), 4), bmin=round(mn, 3), bmax=round(mx, 3))
_TS = r"(?:(?:\d{1,2}:)?\d{1,2}:\d{2})"   # PR #14's timestamp rule, sub_ts arm only
_TS_RANGE = re.compile(rf"(?<!\d)({_TS})\s*(?:-|–|—|~|to)\s*({_TS})(?!\d)", re.IGNORECASE); _TS_ONE = re.compile(rf"(?<!\d)({_TS})(?!\d)")
def _ts(s):
    p = [int(x) for x in s.split(':')]
    if p[-1] >= 60 or (len(p) == 3 and p[1] >= 60): return None
    return float(p[0] * 60 + p[1]) if len(p) == 2 else float(p[0] * 3600 + p[1] * 60 + p[2])
def parse_ts(stem, mxs):
    iv = []; used = []
    for m in _TS_RANGE.finditer(stem):
        x, y = _ts(m.group(1)), _ts(m.group(2))
        if x is None or y is None: continue
        x, y = min(x, y), max(x, y)
        if x <= mxs + 15.0: iv.append((x, y)); used.append(m.span())
    for m in _TS_ONE.finditer(stem):
        if any(u <= m.start() and m.end() <= w for u, w in used): continue
        x = _ts(m.group(1))
        if x is not None and x <= mxs + 15.0: iv.append((x, x))
    return iv
def ts_boost(ch, iv):
    t = torch.arange(len(ch), dtype=torch.float64); m = torch.zeros(len(ch), dtype=torch.bool)
    for x, y in iv: m |= (t >= x - TSPAD) & (t <= y + TSPAD)
    return torch.where(m, ch + max(float(ch.max()) * 1.5, 1e-4), ch)
def enrich(C, st, q, nC):
    """offline diagnostic (uses the annotated evidence span, never the read): share of the attention on the evidence seconds / share of the stored entries there."""
    ea, eb = q.get('ev_a'), q.get('ev_b')
    if ea is None or eb is None or not 0 <= float(eb) - float(ea) <= 120: return None   # 13 LVBench questions have the end before the start: left out
    lo = int(math.floor(float(ea))); hi = max(int(math.ceil(float(eb))), lo + 1); out = {}
    if lo >= nC: return None
    for li, (pc, pt) in st.items():
        o = C.ochk[OWN_G.index(li)].cpu(); m = (o >= lo) & (o < hi); sh = float(m.double().mean())
        f = lambda r: round(float((r * m).sum() / r.sum().clamp_min(1e-30)) / sh, 4)
        out[str(li)] = None if sh == 0 else [f(residual(pc, pt, False)[0]), f(residual(pc, pt, True)[0])]
    return out
def two_pass(C, a, qs, nC, name, LG, META):
    """all biased reads on one store; the cache is not changed. Letters go to LG[question]['<store>.<arm>@o<k>']."""
    S = max(o.shape[1] for o in C.ochk); nrec = C.n[OWN_G[0]] - P0 - C.ochk[0].shape[1]; cr = a / max(1, S + nrec); scr = cr_scale(cr); TL = {}
    nk = lambda q: range(min(len(q['options']), 4)); info = dict(cr=round(cr, 2), cr_scale=round(scr, 4), judge=JL, probe_eq=0, probe_n=0, prefix_ok=0)
    if S <= 1 or scr <= 0:   # the store holds (nearly) the whole video: PR #14 bypasses, every arm is the plain read
        for q in qs:
            for k in nk(q):
                for arm in ARMS: LG[q['id']][f'{name}.{arm}@o{k}'] = LG[q['id']][f'{name}@o{k}']
        return dict(info, bypass=True)
    for q in qs:
        iv = parse_ts(q['question'], float(nC)); mt = META[q['id']][name] = dict(n_ts=len(iv))
        for k in nk(q):
            let, st, ok = probe(C, a, q, k); info['probe_eq'] += int(let == LG[q['id']][f'{name}@o{k}']); info['probe_n'] += 1; info['prefix_ok'] += int(ok)
            r, mr = timeline(C, st, nC, False); s, ms = timeline(C, st, nC, True); TL[(q['id'], k)] = dict(raw=r, sub=s, ts=ts_boost(s, iv) if iv else None)
            if k == 0: mt.update(raw=mr, sub=ms, enrich=enrich(C, st, q, nC))
    for n_, q in enumerate(qs):
        qo = qs[(n_ + max(1, len(qs) // 2)) % len(qs)]; mt = META[q['id']][name]; mt['other_id'] = qo['id'] if len(qs) > 1 else None   # not the next question: same part of the video
        for k in nk(q):
            T = TL[(q['id'], k)]; To = TL.get((qo['id'], k)) if len(qs) > 1 else None
            for arm, tl, gated in (('raw', T['raw'], True), ('raw_nogate', T['raw'], False), ('sub', T['sub'], True), ('sub_ts', T['ts'], True), ('other', To and To['sub'], True)):
                key = f'{name}.{arm}@o{k}'
                if tl is None:
                    if arm == 'sub_ts': LG[q['id']][key] = LG[q['id']][f'{name}.sub@o{k}']   # no time in the stem: the sub read
                    continue
                b, bi = make_bias(C, tl, scr, gated); LG[q['id']][key] = read(C, a, q, [k], bias=b)[k]
                if k == 0: mt[arm + '_bias'] = bi
    return info
def checks_read(F, FID, q):
    """first video of a job, first 32 frames, small budget, on both stores: the bias reaches the right layers, heads and columns and nothing else changes."""
    m = min(NCHK, len(FID)); res = {}; oks = []
    C, a, _ = stream(F[:m], FID[:m], 'full', 0); full = read(C, a, q, [0])[0]; KF = C.bk[OWN_G[0]][0, :, :C.n[OWN_G[0]]].clone(); del C   # keys of every stream token in the first full-attention layer
    fof = torch.cat([torch.full((len(f_),), t, dtype=torch.long) for t, f_ in enumerate(FID[:m])]).to(DEV)   # second of every frame token (stream position - P0)
    for nm in ('ours', 'rand'):
        r = {}; C, a, _ = stream(F[:m], FID[:m], nm, 10 ** 9); r['unlimited_eq_full'] = read(C, a, q, [0])[0] == full; del C
        C, a, st = stream(F[:m], FID[:m], nm, 2048); S = st['store'][0]; base = read(C, a, q, [0])[0]; NKV = C.bk[OWN_G[0]].shape[1]; assert S > 1
        k0 = {li: (C.bk[li][:, :, :C.n[li]].clone(), C.bv[li][:, :, :C.n[li]].clone()) for li in OWN_G}
        # the store columns really are the tokens and seconds the bookkeeping says: token index -> second for every layer; keys = the full stream's keys in the first full layer
        r['ochk_ok'] = all(torch.equal(fof[C.otok[j] - P0], C.ochk[j]) for j in range(len(OWN_G))) and all(torch.equal(C.bk[OWN_G[0]][0, h, P0:P0 + S], KF[h, C.otok[0][h]]) for h in range(NKV))
        let, ps, ok = probe(C, a, q, 0); r['probe_eq'] = let == base; r['content_prefix_ok'] = bool(ok)
        const = lambda x: {rd_: (P0, torch.full((NKV, S), x, device=DEV)) for li in OWN_G for rd_ in READERS[li]}
        r['zero_bias_eq'] = read(C, a, q, [0], bias=const(0.0))[0] == base
        bu, iu = make_bias(C, torch.ones(m, dtype=torch.float64), 1.0, gated=False); r['uniform_eq'] = read(C, a, q, [0], bias=bu)[0] == base and max(abs(iu['bmin']), abs(iu['bmax'])) < 1e-6
        r['inf_bias_eq_hidden'] = read(C, a, q, [0], bias=const(float('-inf')))[0] == read(C, a, q, [0], hide=(HSETS['hall'], (P0, P0 + S)))[0]
        c0 = int(C.ochk[0][0, S // 2]); oh = torch.zeros(m, dtype=torch.float64); oh[c0] = 1.0; bo, _i = make_bias(C, oh, 1.0, gated=False)
        r['onehot_cols_ok'] = set(bo) == set(HSETS['hall']) and all(torch.equal(bo[rd_][1] > 1e-6, C.ochk[j] == c0) for j, li in enumerate(OWN_G) for rd_ in READERS[li])
        # exact effect in the first full-attention layer (its input does not depend on the bias): new weight = w * exp(b) / sum. b differs per KV head and column.
        gen = torch.Generator().manual_seed(1); br = {li: (torch.rand(NKV, S, generator=gen) * 4 - 2).to(DEV) for li in OWN_G}; l0 = OWN_G[0]
        def att(b):
            CAP['on'] = True; CAP['W'] = {}
            try: x = read(C, a, q, [0], bias=b)[0]
            finally: CAP['on'] = False
            w = CAP['W'][l0][0].float(); CAP['W'] = {}; return x, w
        _x, w0 = att(None); xr, w1 = att({rd_: (P0, br[li]) for li in OWN_G for rd_ in READERS[li]}); e = w0.clone(); e[..., P0:P0 + S] *= br[l0].exp().repeat_interleave(NH // NKV, 0)[:, None, :]
        e = e / e.sum(-1, keepdim=True); r['bias_effect_maxdiff'] = round(float((e - w1).abs().max()), 5); r['bias_moves_weights'] = round(float((w0 - w1).abs().max()), 5)
        r['bias_effect_ok'] = r['bias_effect_maxdiff'] < 0.02 and r['bias_moves_weights'] > 2 * r['bias_effect_maxdiff']; r['random_bias_changes_letters'] = xr != base
        r['cache_unchanged'] = all(torch.equal(C.bk[li][:, :, :C.n[li]], k0[li][0]) and torch.equal(C.bv[li][:, :, :C.n[li]], k0[li][1]) for li in OWN_G) and read(C, a, q, [0])[0] == base
        r['ok'] = all(r[x] for x in ('unlimited_eq_full', 'ochk_ok', 'probe_eq', 'content_prefix_ok', 'zero_bias_eq', 'uniform_eq', 'inf_bias_eq_hidden', 'onehot_cols_ok', 'bias_effect_ok', 'cache_unchanged'))
        res[nm] = r; oks.append(r['ok']); del C, k0
    res['pass'] = all(oks); return res

