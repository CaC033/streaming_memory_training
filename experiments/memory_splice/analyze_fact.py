import json, glob, numpy as np, sys
R = [json.loads(l) for f in sorted(glob.glob('results/lvb_fact/p*.jsonl')) for l in open(f)]
Q = [r for r in R if r.get('kind') == 'q']; V = [r for r in R if r.get('kind') == 'video']
L = 'ABCD'
def acc(r, k): return float(int(np.argmax(r['res'][k])) == L.index(r['answer'])) if k in r['res'] else np.nan
keys = sorted({k for r in Q for k in r['res']})
print('questions', len(Q), 'videos done', len(V), 'of 76')
M = {k: np.array([acc(r, k) for r in Q]) for k in keys}
vid = np.array([r['video'] for r in Q]); uv = sorted(set(vid)); idx = {v: np.where(vid == v)[0] for v in uv}
rng = np.random.default_rng(0)
def boot(d):
    ok = ~np.isnan(d); out = []
    for _ in range(2000):
        s = rng.choice(uv, len(uv)); ii = np.concatenate([idx[v] for v in s]); ii = ii[ok[ii]]
        out.append(d[ii].mean())
    return np.percentile(out, [2.5, 97.5])
for k in keys: print(f'{np.nanmean(M[k]):.3f}  n={int((~np.isnan(M[k])).sum())}  {k}')
K = {c: [k for k in keys if k.startswith(c + ' ')][0] for c in ['1', '3', 'A', 'B', 'C', 'D'] if any(k.startswith(c + ' ') for k in keys)}
for a, b in [('A', '3'), ('A', '1'), ('B', '3'), ('C', '3'), ('A', 'C'), ('A', 'B'), ('A', 'D'), ('3', '1')]:
    if a in K and b in K:
        d = M[K[a]] - M[K[b]]; lo, hi = boot(d); print(f'{a}-{b}: {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]')
span = np.array([r['b'] - r['a'] for r in Q])
for lo_, hi_ in [(0, 30), (30, 120), (120, 601)]:
    m = (span >= lo_) & (span < hi_)
    s = ' '.join(f"{c}-3 {np.nanmean((M[K[c]] - M[K['3']])[m]):+.3f}" for c in 'ABC' if c in K)
    print(f'span {lo_}-{hi_}s n={m.sum()}: {s}')
