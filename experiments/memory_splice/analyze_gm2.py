import json, glob, numpy as np
R = [json.loads(l) for f in sorted(glob.glob('results/lvb_gm2/p*.jsonl')) for l in open(f)]
Q = [r for r in R if r.get('kind') == 'q']; G = [r for r in R if r.get('kind') == 'gm']; L = 'ABCD'
keys = list(dict.fromkeys(k for r in Q for k in r['res']))
M = {k: np.array([float(int(np.argmax(r['res'][k])) == L.index(r['answer'])) for r in Q]) for k in keys}
vid = np.array([r['video'] for r in Q]); uv = sorted(set(vid)); vi = {v: np.where(vid == v)[0] for v in uv}; rng = np.random.default_rng(0)
def ci(d):
    o = [d[np.concatenate([vi[v] for v in rng.choice(uv, len(uv))])].mean() for _ in range(2000)]; return np.percentile(o, [2.5, 97.5])
print('questions', len(Q), 'videos', len(uv), 'mean group size', round(float(np.mean([g['mean_group'] for g in G])), 2))
for k in keys: print(f'{M[k].mean():.3f}  {k}')
for t in ['1%', '2%']:
    so = f'second-order representative (mean +/- spread) {t}'
    for b in [f'most-used tokens {t}', f'mean key + coherence-scaled count (GraceKV-style) {t}', f'real representative + count {t}']:
        d = M[so] - M[b]; lo, hi = ci(d); print(f'{t}: second-order - {b.rsplit(" ", 1)[0]}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]')
