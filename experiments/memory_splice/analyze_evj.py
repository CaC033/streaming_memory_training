import json, glob, numpy as np, collections, csv
L = 'ABCDE'; rng = np.random.default_rng(0); items = {}
for f in sorted(glob.glob('results/evj/p*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        for d, r in x['res'].items(): items.setdefault(f"{x['qid']}|{d}", (x['qid'], r, x['answer'], d))
items = list(items.values()); print('items', len(items), 'samples', len({i[0] for i in items}))
acc = lambda r, a, c: float(int(np.argmax(r[c])) == L.index(a))
def boot(a, b, sub=None):
    by = collections.defaultdict(list)
    for cl, r, an, d in items:
        if sub and d != sub: continue
        by[cl].append(acc(r, an, a) - acc(r, an, b))
    ks = list(by); tot = np.array([sum(by[k]) for k in ks]); cnt = np.array([len(by[k]) for k in ks]); bs = []
    for _ in range(2000): i = rng.integers(0, len(ks), len(ks)); bs.append(tot[i].sum() / cnt[i].sum())
    return f'{tot.sum() / cnt.sum():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
conds = sorted(c for c in items[0][1] if isinstance(items[0][1][c], list)); rows = []
for c in conds: v = np.mean([acc(r, a, c) for _, r, a, _ in items]); print(f'{c:80s} {v:.3f}'); rows.append(dict(condition=c, accuracy=round(v, 4)))
W = ['QA-only', 'reconstruction', 'joint reconstruction']
for suf in ['', ' without evidence details']:
    print('==', suf or 'all details')
    for w in W:
        c = f'{w}, overlapping memory + raw 512{suf}'
        for b in [f'raw 512{suf}', f'raw 576{suf}']: s = boot(c, b); print(f'   {c} minus {b}: {s}'); rows.append(dict(condition=f'{c} minus {b}', diff=s))
    for a, b in [('joint reconstruction', 'reconstruction'), ('joint reconstruction', 'QA-only')]:
        ca, cb = f'{a}, overlapping memory + raw 512{suf}', f'{b}, overlapping memory + raw 512{suf}'; s = boot(ca, cb); print(f'   {a} minus {b}{suf}: {s}'); rows.append(dict(condition=f'{a} minus {b}{suf}', diff=s))
        for d in ['120', '240', '480']: print(f'      ask {d}s after evidence: {boot(ca, cb, d)}')
with open('results/evj_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=['condition', 'accuracy', 'diff']); w.writeheader(); w.writerows(rows)
