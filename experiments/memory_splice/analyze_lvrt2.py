import json, glob, numpy as np, collections, csv
L = 'ABCD'; rng = np.random.default_rng(0); Q = {}
for f in sorted(glob.glob('results/lvrt2/p*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'q': Q.setdefault(x['uid'], x)
Q = list(Q.values()); print('questions', len(Q), 'videos', len({x['video'] for x in Q}))
acc = lambda x, c: float(int(np.argmax(x['res'][c])) == L.index(x['answer']))
def boot(a, b):
    by = collections.defaultdict(list)
    for x in Q: by[x['video']].append(acc(x, a) - acc(x, b))
    ks = list(by); tot = np.array([sum(by[k]) for k in ks]); cnt = np.array([len(by[k]) for k in ks]); bs = []
    for _ in range(2000): i = rng.integers(0, len(ks), len(ks)); bs.append(tot[i].sum() / cnt[i].sum())
    return f'{tot.sum() / cnt.sum():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
conds = sorted(Q[0]['res']); rows = []
for c in conds: a = np.mean([acc(x, c) for x in Q]); print(f'{c:100s} {a:.3f}'); rows.append(dict(condition=c, accuracy=round(float(a), 4)))
P = [('fine-tuned with boundary merging (800 samples)', 'fine-tuned with fixed time (800 samples)'), ('original QA-only writer, detected boundaries', 'original QA-only writer, fixed time')]
for a, b in P:
    for s in ['memory', 'memory (key gain 0.5) + raw 3968']:
        x = boot(f'{a}, 8 units: {s}', f'{b}, 8 units: {s}'); print(f'   {a} minus {b} | {s}: {x}'); rows.append(dict(condition=f'{a} minus {b}, {s}', diff=x))
for c in conds:
    if 'raw 3968' in c and 'units' in c: x = boot(c, 'raw 3968'); y = boot(c, 'raw 4096'); print(f'   {c} minus raw 3968: {x} | minus raw 4096: {y}'); rows += [dict(condition=f'{c} minus raw 3968', diff=x), dict(condition=f'{c} minus raw 4096', diff=y)]
    if c.endswith('units: memory'): x = boot(c, 'window only'); print(f'   {c} minus window only: {x}'); rows.append(dict(condition=f'{c} minus window only', diff=x))
with open('results/lvrt2_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=['condition', 'accuracy', 'diff']); w.writeheader(); w.writerows(rows)
