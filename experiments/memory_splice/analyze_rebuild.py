import json, glob, numpy as np
R = [json.loads(l) for f in sorted(glob.glob('results/lvb_rebuild/p*.jsonl')) for l in open(f)]
Q = [r for r in R if r.get('kind') == 'q']; L = 'ABCD'
keys = list(dict.fromkeys(k for r in Q for k in r['res']))
M = {k: np.array([float(int(np.argmax(r['res'][k])) == L.index(r['answer'])) for r in Q]) for k in keys}
vid = np.array([r['video'] for r in Q]); uv = sorted(set(vid)); vi = {v: np.where(vid == v)[0] for v in uv}; rng = np.random.default_rng(0)
def ci(d):
    o = [d[np.concatenate([vi[v] for v in rng.choice(uv, len(uv))])].mean() for _ in range(2000)]; return np.percentile(o, [2.5, 97.5])
print('questions', len(Q), 'videos', len(uv))
for k in keys: print(f'{M[k].mean():.3f}  {k}')
A = lambda n: f'A stored KV {n} + window + carried state'; C = lambda n: f'C fresh rebuild: {n} embeddings + window'; B8 = 'B 8192 embeddings re-fed after window under carried state'
for a, b, nm in [(C(8192), A(8192), 'C8k - A8k (equal tokens)'), (C(8192), B8, 'C8k - B8k (compute-matched)'), (C(8192), A(2048), 'C8k - A2k (equal bytes)'),
                 (C(12288), C(4096), 'C12k - C4k (dose)'), (C(8192), 'C fresh rebuild: window only', 'C8k - fresh window only'),
                 ('C fresh rebuild: window only', 'window only (carried state)', 'fresh window only - carried window only'), (A(8192), 'window only (carried state)', 'A8k - window only')]:
    d = M[a] - M[b]; lo, hi = ci(d); print(f'{nm}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]')
dist = np.array([r['duration'] - r['b'] for r in Q]); dur = np.array([r['duration'] for r in Q])
for nm, m in [('evidence > 30 min before question', dist > 1800), ('evidence <= 30 min', dist <= 1800), ('video > 75 min', dur > 4500), ('video < 45 min', dur < 2700)]:
    print(f'{nm} (n={m.sum()}): C8k {M[C(8192)][m].mean():.3f}  A8k {M[A(8192)][m].mean():.3f}  diff {(M[C(8192)] - M[A(8192)])[m].mean():+.3f}')
