"""Breakfast sanity check of boundary detection with thresholds set by quantiles of the consecutive-chunk change (training persons P03-P08),
so features whose raw cosine is near 1 (summary-token states) are not collapsed to one unit. Change measured either on raw features or on
features centered by the stream running mean. Reports action ARI (single videos) and dish ARI (interleaved dishes), plus boundary
precision/recall vs dominant-action changes between consecutive chunks."""
import json, numpy as np, csv, sys
exec(open('bf_route.py').read().split('\nK = int(')[0])
K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
_Sim = Sim
class SimC(_Sim):
    def __init__(s, K, rule, cchg=False, **kw): _Sim.__init__(s, K, rule, **kw); s.cchg = cchg
    def add(s, c, f):
        if s.rule == 'bound' and s.cchg and s.U:
            mu = s.mu + (f - s.mu) / (s.n + 1); prev = s.prev
            if 1 - float(nrm(prev - mu) @ nrm(f - mu)) <= s.delta:
                s.n += 1; s.mu = mu; s.prev = f; s.U[-1]['m'].append(c); s.U[-1]['sum'] += f; return
            s.n += 1; s.mu = mu; s.prev = f
            if len(s.U) >= s.K: s.pair_merge()
            s.U.append(dict(m=[c], sum=f.copy())); return
        _Sim.add(s, c, f)
Sim = SimC
S_tr = streams(TRP, 60, 1); S_te = streams(set(v.split('_')[0] for v in vid) - TRP, 150, 2)
V_tr = [v for v in byv if v.split('_')[0] in TRP and len(byv[v]) >= 3]; V_te = [v for v in byv if v.split('_')[0] not in TRP and len(byv[v]) >= 3]
def changes(X, vids, cchg):
    d, y = [], []
    for v in vids:
        l = byv[v]; mu = None
        for j, i in enumerate(l):
            f = X[i]; mu = f.copy() if mu is None else mu + (f - mu) / (j + 1)
            if j: a, b = (X[l[j-1]] - mu, f - mu) if cchg else (X[l[j-1]], f); d.append(1 - float(nrm(a) @ nrm(b))); y.append(act[l[j-1]] != act[i])
    return np.array(d), np.array(y)
def auc(d, y):
    from scipy.stats import rankdata
    r = rankdata(d); n1 = y.sum(); n0 = len(y) - n1; return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
rows = []
keys = [k for k in Z.files if k.startswith(('visual_mean', 'summary_'))]
for fk in keys:
    X = Z[fk].astype(np.float32)
    for cchg in [False, True]:
        dtr, ytr = changes(X, V_tr, cchg); dte, yte = changes(X, V_te, cchg)
        grid = [float(np.quantile(dtr, q)) for q in [0.2, 0.35, 0.5, 0.65, 0.8, 0.9]]
        cfgs = [dict(rule='bound', delta=x, center=True, cchg=cchg) for x in grid]
        ba = max(cfgs, key=lambda c: act_metrics(X, V_tr, c, K)); bd = max(cfgs, key=lambda c: dish_metrics(X, S_tr, c, K)[0])
        aa = act_metrics(X, V_te, ba, K); da, dv = dish_metrics(X, S_te, bd, K)
        p = dte > ba['delta']; prec = float(yte[p].mean()) if p.any() else float('nan'); rec = float(p[yte].mean())
        r = dict(feature=fk, change_on='centered' if cchg else 'raw', K=K, action_change_AUC=round(auc(dte, yte), 3), action_ARI=round(aa, 4),
                 boundary_precision=round(prec, 3), boundary_recall=round(rec, 3), frac_boundaries=round(float(p.mean()), 3),
                 action_q=grid.index(ba['delta']), dish_ARI=round(da, 4), dish_halves_same_unit=round(dv, 4))
        rows.append(r); print(json.dumps(r), flush=True)
    if fk == keys[0]:
        r = dict(feature='any', change_on='fixed time', K=K, action_ARI=round(act_metrics(X, V_te, dict(rule='time'), K), 4), dish_ARI=round(dish_metrics(X, S_te, dict(rule='time'), K)[0], 4)); rows.append(r); print(json.dumps(r), flush=True)
fn = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
with open(f'results/bf_bq_K{K}.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
