import json, glob, numpy as np, collections, csv
L = 'ABCDE'; rng = np.random.default_rng(0); items = {}
for f in sorted(glob.glob('results/reader_c/p*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        for d, r in x['res'].items(): items.setdefault(f"{x['qid']}|{d}", (x['qid'], r, x['answer'], d))
items = list(items.values()); print('items', len(items), 'samples', len({i[0] for i in items}))
acc = lambda r, a, c: None if c not in r else float(int(np.argmax(r[c])) == L.index(a))
def boot(a, b):
    by = collections.defaultdict(list)
    for cl, r, an, d in items:
        u, w = acc(r, an, a), acc(r, an, b)
        if u is not None and w is not None: by[cl].append(u - w)
    ks = list(by); tot = np.array([sum(by[k]) for k in ks]); cnt = np.array([len(by[k]) for k in ks]); bs = []
    for _ in range(2000): i = rng.integers(0, len(ks), len(ks)); bs.append(tot[i].sum() / cnt[i].sum())
    return f'{tot.sum() / cnt.sum():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
conds = sorted({c for _, r, _, _ in items for c in r}); rows = []
for c in conds:
    v = [acc(r, a, c) for _, r, a, _ in items]; v = [t for t in v if t is not None]; print(f'{c:100s} {np.mean(v):.3f} (n={len(v)})'); rows.append(dict(condition=c, accuracy=round(float(np.mean(v)), 4)))
Rd, Rm, Bm = 'reader trained on details', 'reader trained on memory + details', 'base model'
pairs = []
for suf in ['', ' without evidence details']:
    pairs += [(f'{Rm}: memory + raw 512{suf}', f'{Rd}: raw 576{suf}'),         # main: each budget-matched input with its own trained reader
              (f'{Rm}: memory + raw 512{suf}', f'{Rm}: raw 512{suf}'),         # memory's contribution inside the memory reader
              (f'{Rm}: memory + raw 512{suf}', f'{Rm}: raw 576{suf}'),
              (f'{Rm}: memory + raw 512{suf}', f'{Rm}: other video memory + raw 512{suf}'),
              (f'{Rd}: raw 576{suf}', f'{Bm}: raw 576{suf}'),
              (f'{Rm}: memory + raw 512{suf}', f'{Bm}: memory + raw 512{suf}'),
              (f'{Bm}: memory + raw 512{suf}', f'{Bm}: raw 576{suf}')]
pairs += [(f'{Rd}: window only', f'{Bm}: window only'), (f'{Rm}: window only', f'{Bm}: window only'), (f'{Rm}: memory only', f'{Rm}: window only'), (f'{Bm}: memory only', f'{Bm}: window only')]
print('== paired differences, sample bootstrap')
for a, b in pairs: s = boot(a, b); print(f'   {a}  minus  {b}: {s}'); rows.append(dict(condition=f'{a} minus {b}', diff=s))
with open('results/reader_c_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=['condition', 'accuracy', 'diff']); w.writeheader(); w.writerows(rows)
