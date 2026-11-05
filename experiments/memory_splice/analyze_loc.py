import json, glob, numpy as np
IDX = {}
for l in open('results/loc/index_ranks.jsonl'):
    r = json.loads(l); IDX[r['uid']] = r
import os
if os.path.exists('results/loc/trained_ranks.jsonl'):
    for l in open('results/loc/trained_ranks.jsonl'):
        r = json.loads(l)
        if r['uid'] in IDX: IDX[r['uid']]['ranks'].update(r['ranks'])
PR = {}
for f in glob.glob('results/loc/probe/p*.jsonl'):
    for l in open(f):
        r = json.loads(l); PR[r['uid']] = r
# probe ranks over the same candidate set (evicted chunks) as the index
for u, r in PR.items():
    if u not in IDX: continue
    ct = r['chunk_times']; nc = IDX[u]['n_cand']; cand = list(range(nc))   # evicted chunks are the first nc chunks (window = last chunks)
    s = np.array(r['score'][:nc]); order = np.argsort(-s); rk = {c: i for i, c in enumerate(order)}
    ev = [k for k in cand if ct[k][0] < r['b'] + 1 and ct[k][1] > r['a']]
    IDX[u]['ranks']['yes/no probe (question first, keyframe)'] = sorted(rk[e] for e in ev)
U = sorted(IDX); vids = np.array([IDX[u]['video'] for u in U]); uv = sorted(set(vids)); vi = {v: np.where(vids == v)[0] for v in uv}
meths = sorted({m for u in U for m in IDX[u]['ranks']})
def met(rk, k): return float(min(rk) < k)
def cov(rk, k): return float(np.mean([x < k for x in rk]))
rng = np.random.default_rng(0)
def ci(d):
    o = [np.nanmean(d[np.concatenate([vi[v] for v in rng.choice(uv, len(uv))])]) for _ in range(2000)]; return np.percentile(o, [2.5, 97.5])
print('questions', len(U), 'mean candidates', np.mean([IDX[u]['n_cand'] for u in U]).round(1), 'mean evidence chunks', np.mean([IDX[u]['n_ev'] for u in U]).round(2))
rows = {}
for m in meths:
    have = [u for u in U if m in IDX[u]['ranks']]
    h = {k: np.array([met(IDX[u]['ranks'][m], k) if m in IDX[u]['ranks'] else np.nan for u in U]) for k in [1, 3, 12]}
    c12 = np.array([cov(IDX[u]['ranks'][m], 12) if m in IDX[u]['ranks'] else np.nan for u in U]); rows[m] = (h, c12)
    print(f"{m:42s} n={len(have):4d} hit@1 {np.nanmean(h[1]):.3f} hit@3 {np.nanmean(h[3]):.3f} hit@12 {np.nanmean(h[12]):.3f} cover@12 {np.nanmean(c12):.3f}")
best_idx = max([m for m in meths if m.startswith('L')], key=lambda m: np.nanmean(rows[m][0][3]))
print('best untrained index by hit@3:', best_idx)
P = 'yes/no probe (question first, keyframe)'
if P in rows:
    for k in [1, 3, 12]:
        d = rows[P][0][k] - rows[best_idx][0][k]; lo, hi = ci(d); print(f'probe - best index hit@{k}: {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]')

for m in [x for x in meths if x.startswith('trained')]:
    for ref in [P, best_idx]:
        if ref in rows:
            d = rows[m][0][3] - rows[ref][0][3]; lo, hi = ci(d); print(f'{m} - {ref} hit@3: {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]')
