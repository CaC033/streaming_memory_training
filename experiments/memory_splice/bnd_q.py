import numpy as np
from seg_sim import load, nrm
R = load('train'); pos, neg = [], []
for r in R:
    X = r['feat'][:, 5].float().numpy(); seg = [c['seg'] for c in r['chunks']]          # layer 23
    for t in range(1, len(X)): (pos if seg[t] != seg[t - 1] else neg).append(1 - float(nrm(X[t - 1]) @ nrm(X[t])))
pos, neg = np.array(pos), np.array(neg)
print('switch quantiles', np.round(np.percentile(pos, [5, 10, 25, 50]), 4), 'same quantiles', np.round(np.percentile(neg, [50, 75, 90, 95, 99]), 4))
for d in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15]: print(f'threshold {d}: recall {np.mean(pos > d):.3f}, false alarm {np.mean(neg > d):.3f}')
