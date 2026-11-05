"""Breakfast sanity check of the bounded online merge rules from seg_sim.py (K units, stream-running-mean centering), on the cached 16 s chunk
features (results/bf_sum/feats_c16.npz; chunks encoded alone). Two stream types on test persons P09-P15: (1) interleaved dishes: 4 videos of one
person, each split in two halves, halves shuffled (the Breakfast analogue of the interrupted splices); metrics: both halves of a dish in one unit,
ARI vs dish. (2) single videos: ARI vs dominant action. Thresholds are picked on training persons P03-P08 (best ARI), then applied to test."""
import json, random, numpy as np, csv, sys
from collections import defaultdict
from seg_sim import Sim, ari, nrm
TRP = {'P03', 'P04', 'P05', 'P06', 'P07', 'P08'}
Z = np.load('results/bf_sum/feats_c16.npz'); vid = Z['vid']; seg = Z['seg']; cov = [json.loads(x) for x in Z['cov']]
act = np.array([max(c, key=c.get) if c else 'none' for c in cov]); byv = defaultdict(list)
for i in range(len(vid)): byv[vid[i]].append(i)
for v in byv: byv[v].sort(key=lambda i: seg[i])
def streams(persons, n, seed):
    rr = random.Random(seed); byp = defaultdict(list)
    for v, l in byv.items():
        if v.split('_')[0] in persons and len(l) >= 2: byp[v.split('_')[0]].append(v)
    ps = [p for p, l in byp.items() if len(l) >= 4]; out = []
    for _ in range(n):
        pick = rr.sample(byp[rr.choice(ps)], 4); visits = []
        for v in pick:
            l = byv[v]; h = (len(l) + 1) // 2; visits += [(v, 0, l[:h]), (v, 1, l[h:])]
        while True:
            rr.shuffle(visits); pos = {(v, k): j for j, (v, k, _) in enumerate(visits)}
            if all(pos[(v, 0)] + 1 < pos[(v, 1)] for v in pick): break
        out.append(([i for _, _, l in visits for i in l], [(v, k) for v, k, l in visits for _ in l]))
    return out
def run(X, idx, cfg, K):
    s = Sim(K, **cfg)
    for j, i in enumerate(idx): s.add(j, X[i])
    lab = {m: u_ for u_, u in enumerate(s.U) for m in u['m']}; return [lab[j] for j in range(len(idx))]
def dish_metrics(X, ss, cfg, K):
    a, vs = [], []
    for idx, tags in ss:
        lab = run(X, idx, cfg, K); a.append(ari(lab, [t[0] for t in tags])); per = defaultdict(lambda: [set(), set()])
        for l_, t in zip(lab, tags): per[t[0]][t[1]].add(l_)
        vs.append(np.mean([float(len(p[0] & p[1]) > 0) for p in per.values()]))
    return float(np.mean(a)), float(np.mean(vs))
def act_metrics(X, vids, cfg, K): return float(np.nanmean([ari(run(X, byv[v], cfg, K), [act[i] for i in byv[v]]) for v in vids]))
K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
S_tr = streams(TRP, 60, 1); S_te = streams(set(v.split('_')[0] for v in vid) - TRP, 150, 2)
V_tr = [v for v in byv if v.split('_')[0] in TRP and len(byv[v]) >= 3]; V_te = [v for v in byv if v.split('_')[0] not in TRP and len(byv[v]) >= 3]
rows = []
for fk in ['visual_mean_L8', 'visual_mean_L24', 'visual_mean_L32', 'summary_last_L8', 'summary_mean_L16']:
    X = Z[fk].astype(np.float32)
    fam = [('fixed time', [dict(rule='time')])]
    for cen in [False, True]:
        t = ', centered' if cen else ''
        fam.append((f'threshold (tuned){t}', [dict(rule='thr', tau=x, center=cen) for x in [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]]))
        fam.append((f'always new, merge most similar pair{t}', [dict(rule='agg', center=cen)]))
        fam.append((f'always new, merge most similar pair, size penalty (tuned){t}', [dict(rule='agg', lam=x, center=cen) for x in [0.05, 0.1, 0.2]]))
        fam.append((f'always new, merge most similar adjacent pair{t}', [dict(rule='agg_adj', center=cen)]))
        fam.append((f'detected boundaries (tuned change threshold), merge most similar adjacent pair{t}', [dict(rule='bound', delta=x, center=cen) for x in [0.01, 0.02, 0.04, 0.08, 0.12, 0.2, 0.3]]))
        fam.append((f'join previous unit if similar (tuned), merge most similar adjacent pair{t}', [dict(rule='adj_thr', tau=x, center=cen) for x in ([-0.2, 0.0, 0.2, 0.4, 0.6] if cen else [0.5, 0.7, 0.8, 0.9, 0.95])]))
    for nm, cfgs in fam:
        bd = max(cfgs, key=lambda c: dish_metrics(X, S_tr, c, K)[0]); ba = max(cfgs, key=lambda c: act_metrics(X, V_tr, c, K))
        da, dv = dish_metrics(X, S_te, bd, K); aa = act_metrics(X, V_te, ba, K)
        r = dict(feature=fk, rule=nm, K=K, dish_ARI=round(da, 4), dish_halves_same_unit=round(dv, 4), dish_cfg=json.dumps(bd), action_ARI=round(aa, 4), action_cfg=json.dumps(ba)); rows.append(r); print(json.dumps(r), flush=True)
with open(f'results/bf_route3_K{K}.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
