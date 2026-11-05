
import numpy as np, glob, json
from collections import defaultdict
def auc(pos, neg):
    x = np.concatenate([pos, neg]); r = x.argsort().argsort() + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
for C in [16, 8, 4]:
    D = [np.load(f) for f in sorted(glob.glob(f'results/segemb_bf/c{C}_part*.npz'))]
    emb = np.concatenate([d['emb'] for d in D]).astype(np.float32); vid = np.concatenate([d['video'] for d in D]); seg = np.concatenate([d['seg'] for d in D])
    cov = [json.loads(x) for d in D for x in d['cover']]; act = np.array([max(c, key=c.get) if c else 'none' for c in cov])
    pur = np.array([max(c.values()) / sum(c.values()) if c else 0 for c in cov])
    byv = defaultdict(list); [byv[v].append(i) for i, v in enumerate(vid)]
    out = []
    for li, L in enumerate(D[0]['layers']):
        row = [int(L)]
        for mode in ['global mean removed', 'per-video mean removed', 'running mean of earlier segments removed']:
            P, N = [], []
            for v, l in byv.items():
                l = sorted(l, key=lambda i: seg[i]); X = emb[l, li]
                if mode == 'global mean removed': X = X - emb[:, li].mean(0)
                elif mode == 'per-video mean removed': X = X - X.mean(0)
                else:
                    cs = np.cumsum(X, 0); prev = np.vstack([X[:1], cs[:-1] / np.arange(1, len(X))[:, None]]); X = X - prev
                X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6); S = X @ X.T
                a = act[l]; s = seg[l]; p = pur[l]
                for i in range(len(l)):
                    for j in range(i + 2, len(l)):
                        if p[i] < 0.7 or p[j] < 0.7: continue
                        (P if a[i] == a[j] else N).append(S[i, j])
            row.append(round(float(auc(np.array(P), np.array(N))), 3))
        out.append(row)
    print('chunk', C, 'pairs same/diff action', len(P), len(N)); [print('  layer', r[0], 'AUC global/per-video/running:', r[1:]) for r in out]
