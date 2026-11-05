import numpy as np, glob
rows = []
for f in sorted(glob.glob('results/spec_drift/*.npz')):
    z = np.load(f, allow_pickle=True); marks = list(z['marks']); full = z['full'].astype(np.float32); fm = list(z['fresh_marks']); fr = z['fresh'].astype(np.float32)
    get = lambda m: full[marks.index(m)] if m in marks else None
    s2, s60 = get(2), get(60)
    if s2 is None or s60 is None: continue
    f60 = fr[fm.index(60)]; f2 = fr[fm.index(2)]
    rel = lambda a, b: np.median(np.abs(a - b) / (np.abs(b) + 1e-6))
    top = lambda a, k=8: a[..., :k]
    fro = lambda a: np.sqrt((a ** 2).sum(-1))
    rows.append(dict(v=f.split('/')[-1][:-4], carried60_vs_carried2=rel(s60, s2), carried60_vs_fresh60=rel(s60, f60), fresh60_vs_fresh2=rel(f60, f2),
                     top8_carried60_vs_fresh60=rel(top(s60), top(f60)), fro_ratio_60_over_fresh60=np.median(fro(s60) / (fro(f60) + 1e-6)),
                     fro_ratio_60_over_2=np.median(fro(s60) / (fro(s2) + 1e-6)), erank60=np.median(np.exp(-((s60 / s60.sum(-1, keepdims=True)) * np.log(s60 / s60.sum(-1, keepdims=True) + 1e-12)).sum(-1))),
                     erank_f60=np.median(np.exp(-((f60 / f60.sum(-1, keepdims=True)) * np.log(f60 / f60.sum(-1, keepdims=True) + 1e-12)).sum(-1)))))
    # per-layer
for r in rows: print({k: (round(float(x), 3) if not isinstance(x, str) else x) for k, x in r.items()})
if rows:
    print('\nMEDIAN over videos (n=%d):' % len(rows))
    for k in rows[0]:
        if k != 'v': print(f'  {k}: {np.median([r[k] for r in rows]):.3f}')
# norm trajectory
traj = []
for f in sorted(glob.glob('results/spec_drift/*.npz')):
    s = np.load(f, allow_pickle=True)['summ']; ch = s[:, 0]; fro = s[:, 1:25]
    for m in [2, 10, 30, 60, 90]:
        i = np.argmin(np.abs(ch - (m * 60 / 16 - 1)))
        traj.append((m, float(np.median(fro[i] / fro[np.argmin(np.abs(ch - (2 * 60 / 16 - 1)))]))))
import collections
d = collections.defaultdict(list)
for m, x in traj: d[m].append(x)
print('median Frobenius norm relative to minute 2 (mean over heads, median over layers/videos):', {m: round(float(np.median(v)), 3) for m, v in d.items()})
