import json, glob, numpy as np
L = 'ABCD'; D = {}
for f in glob.glob('results/lvb_renorm/*_p*.jsonl'):
    mode = f.split('/')[-1].split('_p')[0]
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'q': D.setdefault(mode, {})[r['uid']] = r
modes = sorted(D); print({m: len(D[m]) for m in modes})
U = sorted(set.intersection(*[set(D[m]) for m in modes])); print('common questions', len(U))
acc = lambda r, k: float(int(np.argmax(r['res'][k])) == L.index(r['answer'])) if k in r['res'] else np.nan
vid = np.array([D[modes[0]][u]['video'] for u in U]); uv = sorted(set(vid)); vi = {v: np.where(vid == v)[0] for v in uv}; rng = np.random.default_rng(0)
def ci(d):
    o = [np.nanmean(d[np.concatenate([vi[v] for v in rng.choice(uv, len(uv))])]) for _ in range(2000)]; return np.percentile(o, [2.5, 97.5])
K1 = '1 state + window + stored evidence KV'; KD = 'D other-video state + window + stored evidence KV'; KW = 'window only'; K3 = '3 fresh state + no window + clean evidence KV'
A = {m: {k: np.array([acc(D[m][u], k) for u in U]) for k in [K1, KD, KW, K3]} for m in modes}
for m in modes: print(m, {k[:28]: round(float(np.nanmean(A[m][k])), 3) for k in [KW, K1, KD, K3]})
base = A['none'][K1]
for m in [x for x in modes if x != 'none']:
    d = A[m][K1] - base; lo, hi = ci(d); print(f'{m} - none (stored KV + window + state): {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]')
    d = A[m][KW] - A['none'][KW]; lo, hi = ci(d); print(f'   {m} - none (window only): {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]')
for m in modes:
    d = A[m][K1] - A[m][KD]; lo, hi = ci(d); print(f'{m}: own - other-video state: {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]')
g = np.nanmean(A['none'][K3] - base); print('gap to evidence-only (none):', round(float(g), 3), '| fresh closes', round(float(np.nanmean(A['fresh'][K1] - base) / g), 2) if 'fresh' in A else '')
dur = np.array([D['none'][u]['duration'] for u in U])
for nm, msk in [('> 75 min', dur > 4500), ('< 45 min', dur < 2700)]:
    print(nm, {m: round(float(np.nanmean(A[m][K1][msk])), 3) for m in modes}, 'n', int(msk.sum()))
