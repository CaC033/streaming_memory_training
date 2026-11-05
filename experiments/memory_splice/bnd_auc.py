"""Can consecutive-chunk features detect true content switches online? AUC of (1 - cosine(chunk t-1, chunk t)) for chunks whose majority source
segment differs from the previous chunk's vs the same; per layer, raw and centered by the running stream mean; also 'novelty' = 1 - cosine to the
previous unit-like running window (mean of the last 3 chunks)."""
import glob, numpy as np, torch
from seg_sim import load, nrm
FULL = [3, 7, 11, 15, 19, 23, 27, 31]
def auc(pos, neg):
    x = np.concatenate([pos, neg]); r = x.argsort(kind='stable').argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
for split in ['train', 'test']:
    R = load(split); print('==', split, len(R))
    for i, li in enumerate(FULL):
        res = {}
        for mode in ['raw', 'centered', 'window3 centered']:
            pos, neg = [], []
            for r in R:
                X = r['feat'][:, i].float().numpy(); seg = [c['seg'] for c in r['chunks']]; mu = np.zeros_like(X[0]); n = 0
                for t in range(len(X)):
                    n += 1; mu = mu + (X[t] - mu) / n
                    if t == 0: continue
                    if mode == 'raw': d = 1 - float(nrm(X[t - 1]) @ nrm(X[t]))
                    elif mode == 'centered': d = 1 - float(nrm(X[t - 1] - mu) @ nrm(X[t] - mu))
                    else: d = 1 - float(nrm(X[max(0, t - 3):t].mean(0) - mu) @ nrm(X[t] - mu))
                    (pos if seg[t] != seg[t - 1] else neg).append(d)
            res[mode] = auc(np.array(pos), np.array(neg))
        print(f'   layer {li:2d}: ' + ' | '.join(f'{k} AUC {v:.3f}' for k, v in res.items()) + f' | switches {len(pos)} vs same {len(neg)}', flush=True)
