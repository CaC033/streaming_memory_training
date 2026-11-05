import json, glob, numpy as np, collections, csv
L = 'ABCD'; rng = np.random.default_rng(0); Q = {}; routes = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sorted(glob.glob('results/lvrt/p*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'q':
            Q.setdefault(x['uid'], x)
Q = list(Q.values()); print('questions', len(Q), 'videos', len({x['video'] for x in Q}))
for x in Q:
    for nm, v in x.get('route', {}).items(): routes[nm]['cov'].append(v['cov']); routes[nm]['pur'].append(v['pur']); routes[nm]['largest'].append(v['sizes'][0])
acc = lambda x, c: float(int(np.argmax(x['res'][c])) == L.index(x['answer']))
def boot(a, b):
    by = collections.defaultdict(list)
    for x in Q:
        if a in x['res'] and b in x['res']: by[x['video']].append(acc(x, a) - acc(x, b))
    ks = list(by); tot = np.array([sum(by[k]) for k in ks]); cnt = np.array([len(by[k]) for k in ks]); bs = []
    for _ in range(2000): i = rng.integers(0, len(ks), len(ks)); bs.append(tot[i].sum() / cnt[i].sum())
    return f'{tot.sum() / cnt.sum():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
conds = sorted(Q[0]['res']); rows = []
for c in conds: a = np.mean([acc(x, c) for x in Q]); print(f'{c:100s} {a:.3f}'); rows.append(dict(condition=c, accuracy=round(float(a), 4)))
print('== routing metrics (evidence = chunks overlapping the question interval)')
for nm, v in sorted(routes.items()): print(f'   {nm:80s} ' + ' '.join(f'{k} {np.mean(x):.3f}' for k, x in v.items()))
names = sorted({c.split(', ')[0] + ', ' + c.split(', ')[1] if c.startswith('semantic') else c.split(',')[0] for c in conds if 'units:' in c})
rules = sorted({c.rsplit(', ', 1)[0] for c in conds if 'units:' in c and c.count(',') >= 1})
for k in [4, 16]:
    cp = 4096 - 16 * k; print(f'== {k} units (memory {16 * k} tokens + raw {cp})')
    for c in conds:
        if f', {k} units: memory' in c and not c.startswith('fixed time'):
            nm = c.split(f', {k} units: ')[0]; suf = c.split(f', {k} units: ')[1]; s = boot(c, f'fixed time, {k} units: {suf}'); print(f'   {nm} | {suf} minus fixed time: {s}'); rows.append(dict(condition=f'{c} minus fixed time', diff=s))
    for c in conds:
        if f', {k} units: memory (key gain 0.5) + raw' in c:
            s = boot(c, f'raw {cp}'); s2 = boot(c, 'raw 4096'); print(f'   {c} minus raw {cp}: {s} | minus raw 4096: {s2}'); rows.append(dict(condition=f'{c} minus raw {cp}', diff=s)); rows.append(dict(condition=f'{c} minus raw 4096', diff=s2))
        if c.endswith(f', {k} units: memory'): s = boot(c, 'window only'); print(f'   {c} minus window only: {s}'); rows.append(dict(condition=f'{c} minus window only', diff=s))
with open('results/lvrt_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=['condition', 'accuracy', 'diff']); w.writeheader(); w.writerows(rows)
