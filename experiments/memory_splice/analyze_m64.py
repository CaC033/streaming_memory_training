import json, glob, numpy as np, collections, csv
L = 'ABCDE'; rng = np.random.default_rng(0); items = {}
for f in sorted(glob.glob('results/evm64/p*.jsonl')):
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
    v = [acc(r, a, c) for _, r, a in items]; v = [t for t in v if t is not None]; print(f'{c:100s} {np.mean(v):.3f}'); rows.append(dict(condition=c, accuracy=round(float(np.mean(v)), 4)))
W = {'reconstruction 16 tokens': 512, 'reconstruction 64 tokens, old (duplicated queries)': 320, 'reconstruction 64 tokens, retrained with diverse queries': 320}
pairs = []
for suf in ['', ' without evidence details']:
    for w, cp in W.items(): pairs += [(f'{w}: memory + raw {cp}{suf}', f'raw 576{suf}'), (f'{w}: memory + raw {cp}{suf}', f'raw {cp}{suf}')]
    n, o, s16 = [f'{w}: memory + raw {cp}{suf}' for w, cp in W.items()][2], [f'{w}: memory + raw {cp}{suf}' for w, cp in W.items()][1], [f'{w}: memory + raw {cp}{suf}' for w, cp in W.items()][0]
    pairs += [(n, o), (n, s16)]
ws = list(W); pairs += [(f'{ws[2]}: memory', f'{ws[1]}: memory'), (f'{ws[2]}: memory', f'{ws[0]}: memory')] + [(f'{w}: memory', 'window only') for w in ws]
print('== paired differences, sample bootstrap')
for a, b in pairs: s = boot(a, b); print(f'   {a}  minus  {b}: {s}'); rows.append(dict(condition=f'{a} minus {b}', diff=s))
with open('results/evm64_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=['condition', 'accuracy', 'diff']); w.writeheader(); w.writerows(rows)
