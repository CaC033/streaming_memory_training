import json, glob, numpy as np, collections, csv
L = 'ABCDE'; rng = np.random.default_rng(0); items = {}
for f in sorted(glob.glob('results/evbud/p*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        for d, r in x['res'].items(): items.setdefault(f"{x['qid']}|{d}", (x['qid'], r, x['answer']))
items = list(items.values()); print('items', len(items), 'samples', len({i[0] for i in items}))
acc = lambda r, a, c: None if c not in r else float(int(np.argmax(r[c])) == L.index(a))
def boot(a, b):
    by = collections.defaultdict(list)
    for cl, r, an in items:
        u, w = acc(r, an, a), acc(r, an, b)
        if u is not None and w is not None: by[cl].append(u - w)
    ks = list(by); tot = np.array([sum(by[k]) for k in ks]); cnt = np.array([len(by[k]) for k in ks]); bs = []
    for _ in range(2000): i = rng.integers(0, len(ks), len(ks)); bs.append(tot[i].sum() / cnt[i].sum())
    return f'{tot.sum() / cnt.sum():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
conds = sorted({c for _, r, _ in items for c in r}); rows = []
for c in conds:
    v = [acc(r, a, c) for _, r, a in items]; v = [t for t in v if t is not None]; rows.append(dict(condition=c, accuracy=round(float(np.mean(v)), 4)))
    if c.startswith('raw') or c.startswith('window') or c.endswith(': memory'): print(f'{c:90s} {np.mean(v):.3f}')
print('== memory + raw (total - memory tokens) minus raw total, sample bootstrap')
for c in conds:
    if c.startswith('total '):
        t = c.split(':')[0].split()[1]; suf = ' without evidence details' if c.endswith('without evidence details') else ''
        a = np.mean([acc(r, an, c) for _, r, an in items]); s = boot(c, f'raw {t}{suf}'); print(f'   {c:95s} {a:.3f}  vs raw {t}{suf}: {s}'); rows.append(dict(condition=f'{c} minus raw {t}{suf}', diff=s))
with open('results/evbud_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=['condition', 'accuracy', 'diff']); w.writeheader(); w.writerows(rows)
