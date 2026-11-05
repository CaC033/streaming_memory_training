"""Offline search of online merge rules under a bounded number of units (default K=4), on saved per-chunk features (results/segfeat).
Chunks enter the memory in time order when evicted (window 4096 tokens), so the state at an ask is the state after a prefix of chunks.
QA-usefulness metrics at each ask (d >= 120 s): both evidence visits in one unit; evidence coverage of the evidence unit (unit holding most evicted
evidence chunks); purity of that unit; F = harmonic mean; the question's top-ranked unit is the evidence unit; largest unit share; ARI vs source video."""
import json, glob, math, sys, itertools, numpy as np, torch, csv
FULL = [3, 7, 11, 15, 19, 23, 27, 31]; W = 4096
def load(split): return sum([torch.load(f, weights_only=False) for f in sorted(glob.glob(f'results/segfeat/{split}_p*.pt'))], [])
def prefix_len(ntok, k):
    out, tot = 0, 0
    for n in reversed(ntok[:k + 1]):
        if out and tot + n > W: break
        out += 1; tot += n
    return k + 1 - out
def ari(a, b):
    from collections import Counter
    n = len(a); comb = lambda x: x * (x - 1) / 2
    if n < 2: return float('nan')
    nij = Counter(zip(a, b)); ai = Counter(a); bj = Counter(b)
    s = sum(comb(v) for v in nij.values()); sa = sum(comb(v) for v in ai.values()); sb = sum(comb(v) for v in bj.values()); e = sa * sb / comb(n); mx = (sa + sb) / 2
    return float((s - e) / (mx - e)) if mx != e else float('nan')
def nrm(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)
class Sim:
    """Units hold member chunk ids and the sum of member features. rule: time | thr | agg | agg_adj; lam: size penalty; center: subtract the running
    mean of all chunks seen so far (online) before cosine."""
    def __init__(s, K, rule, tau=0.6, lam=0.0, center=False, span=2, delta=0.08): s.K, s.rule, s.tau, s.lam, s.center, s.span, s.delta = K, rule, tau, lam, center, span, delta; s.U = []; s.mu = None; s.n = 0; s.prev = None
    def rep(s, u): x = u['sum'] / len(u['m']); return nrm(x - s.mu if s.center else x)
    def add(s, c, f):
        s.n += 1; s.mu = f.copy() if s.mu is None else s.mu + (f - s.mu) / s.n; U = s.U
        if not U: U.append(dict(m=[c], sum=f.copy())); s.prev = f; return
        if s.rule == 'bound':
            prev = s.prev; s.prev = f
            if prev is not None and 1 - float(nrm(prev) @ nrm(f)) <= s.delta: U[-1]['m'].append(c); U[-1]['sum'] += f; return
        elif s.rule == 'time':
            if len(U[-1]['m']) < s.span: U[-1]['m'].append(c); U[-1]['sum'] += f; return
        elif s.rule == 'adj_thr':
            fc = nrm(f - s.mu if s.center else f)
            if float(s.rep(U[-1]) @ fc) > s.tau: U[-1]['m'].append(c); U[-1]['sum'] += f; return
        elif s.rule == 'thr':
            fc = nrm(f - s.mu if s.center else f); sims = np.array([s.rep(u) @ fc for u in U]); j = int(sims.argmax())
            if sims[j] > s.tau: U[j]['m'].append(c); U[j]['sum'] += f; return
        if len(U) >= s.K: s.pair_merge()
        U.append(dict(m=[c], sum=f.copy()))
    def pair_merge(s):
        U = s.U; n = len(U)
        if s.rule == 'time':
            cnt = [len(U[i]['m']) + len(U[i + 1]['m']) for i in range(n - 1)]; i = int(np.argmin(cnt)); j = i + 1
        else:
            R = np.stack([s.rep(u) for u in U]); Sm = R @ R.T; np.fill_diagonal(Sm, -9)
            if s.lam: sz = np.array([len(u['m']) for u in U], float); Sm = Sm - s.lam * np.log(sz[:, None] + sz[None, :])
            if s.rule in ('agg_adj', 'adj_thr', 'bound'):
                order = np.argsort([min(u['m']) for u in U]); M = np.full_like(Sm, -1e9)
                for a, b in zip(order[:-1], order[1:]): M[a, b] = M[b, a] = Sm[a, b]
                Sm = M
            i, j = divmod(int(Sm.argmax()), n); i, j = min(i, j), max(i, j)
        U[i]['m'] += U[j]['m']; U[i]['sum'] += U[j]['sum']; U.pop(j)
def metrics(R, feat_fn, qfeat_fn, cfg, K):
    out = {k: [] for k in ['visits_same', 'ev_cov', 'ev_pur', 'F', 'q_top_is_ev', 'largest', 'ari_video', 'ev_capacity', 'ev_units']}
    for r in R:
        X = feat_fn(r); ch = r['chunks']; nC = len(ch); evset = set(r['ev_chunks']); qv = qfeat_fn(r)
        snaps = {}
        for d, k in r['asks'].items():
            if d >= 120: snaps.setdefault(prefix_len(r['ntok'], k), []).append(d)
        if not snaps: continue
        sim = Sim(K, **cfg)
        for c in range(max(snaps) + 1):
            if c in snaps:
                U = sim.U; ev = [c_ for c_ in range(c) if c_ in evset]
                if not ev or not U: continue
                lab = {m: i for i, u in enumerate(U) for m in u['m']}
                cnt = [sum(1 for m in u['m'] if m in evset) for u in U]; j = int(np.argmax(cnt)); uj = U[j]
                cov = cnt[j] / len(ev); pur = cnt[j] / len(uj['m']); F = 2 * cov * pur / (cov + pur) if cov + pur else 0
                v1 = {lab[m] for m in ev if ch[m]['visit'] == 1}; v2 = {lab[m] for m in ev if ch[m]['visit'] == 2}
                reps = np.stack([sim.rep(u) for u in U]); qq = nrm(qv - sim.mu if cfg.get('center') else qv); top = int(np.argmax(reps @ qq))
                for _ in snaps[c]:
                    if v1 and v2: out['visits_same'].append(float(len(v1 & v2) > 0))
                    out['ev_cov'].append(cov); out['ev_pur'].append(pur); out['F'].append(F); out['q_top_is_ev'].append(float(top == j))
                    out['ev_capacity'].append(sum(cnt[i] / len(u['m']) for i, u in enumerate(U))); out['ev_units'].append(sum(1 for x in cnt if x))
                    out['largest'].append(max(len(u['m']) for u in U) / c); out['ari_video'].append(ari([lab[m] for m in range(c)], [ch[m]['video'] for m in range(c)]))
            if c < nC: sim.add(c, X[c])
    return {k: float(np.nanmean(v)) if v else float('nan') for k, v in out.items()}
if __name__ == '__main__':
    split = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 4; R = load(split); print(split, 'streams', len(R), 'K', K, flush=True)
    FEATS = {f'mean visual state, layer {li}': (lambda i: (lambda r: r['feat'][:, i].float().numpy(), lambda r: r['q_stem'][i].float().numpy()))(i) for i, li in enumerate(FULL) if li in (7, 23, 31)}
    FEATS['mean visual state, layers 3-31 concatenated'] = (lambda r: nrm(r['feat'].float().numpy()).reshape(len(r['ntok']), -1), lambda r: nrm(r['q_stem'].float().numpy()).reshape(-1))
    CFGS = [('fixed time', dict(rule='time'))]
    for cen in [False, True]:
        tag = ', centered' if cen else ''
        for tau in [0.6, 0.8, 0.9]: CFGS.append((f'threshold {tau}{tag}', dict(rule='thr', tau=tau, center=cen)))
        CFGS.append((f'always new, merge most similar adjacent pair{tag}', dict(rule='agg_adj', center=cen)))
        for tau in ([0.0, 0.2, 0.4] if cen else [0.6, 0.8, 0.9, 0.95]): CFGS.append((f'join previous unit if similarity > {tau}, else new; merge most similar adjacent pair{tag}', dict(rule='adj_thr', tau=tau, center=cen)))
    rows = []
    for fn, (ff, qf) in FEATS.items():
        for cn, cfg in CFGS:
            if cfg['rule'] == 'time' and rows and any(r['rule'] == 'fixed time' for r in rows): continue
            if qf is None: qf_ = lambda r: np.zeros(r['key'].shape[1])
            else: qf_ = qf
            if cfg['rule'] == 'thr' and fn == 'semantic writer key' and cfg.get('center'): continue
            m = metrics(R, ff, qf_, cfg, K); row = dict(feature=fn if cfg['rule'] != 'time' else '-', rule=cn, **{k: round(v, 4) for k, v in m.items()}); rows.append(row)
            print(json.dumps(row), flush=True)
    with open(f'results/segsim2_{split}_K{K}.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
