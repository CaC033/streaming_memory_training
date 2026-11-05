import json, glob, sys, numpy as np, collections, csv
L = 'ABCDE'; rng = np.random.default_rng(0); D = sys.argv[1]; items = {}
PFX = sys.argv[2] if len(sys.argv) > 2 else ''
for f in sorted(glob.glob(f'results/{D}/{PFX}*.jsonl')):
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
for c in conds: v = [acc(r, a, c) for _, r, a in items]; v = [t for t in v if t is not None]; print(f'{c:110s} {np.mean(v):.3f}'); rows.append(dict(condition=c, accuracy=round(float(np.mean(v)), 4)))
names = sorted({c.rsplit(': memory', 1)[0] for c in conds if ': memory' in c})
def cap(nm): return [c.split('memory + raw ')[1] for c in conds if c.startswith(nm + ': memory + raw ') and 'without' not in c][0]
print('== boundary minus fixed time (same unit count, same training length)')
for nb in [n for n in names if 'boundary' in n]:
    nt = nb.replace('boundary merging', 'fixed time'); cp = cap(nb)
    for s in ['memory', f'memory + raw {cp}', f'memory + raw {cp} without evidence details']:
        x = boot(f'{nb}: {s}', f'{nt}: {s}'); print(f'   {nb} | {s}: {x}'); rows.append(dict(condition=f'{nb} minus {nt}, {s}', diff=x))
print('== vs raw 576 and window only')
for nm in names:
    cp = cap(nm)
    for a, b in [(f'memory + raw {cp}', 'raw 576'), (f'memory + raw {cp} without evidence details', 'raw 576 without evidence details'), ('memory', 'window only')]:
        x = boot(f'{nm}: {a}', b); print(f'   {nm} | {a} minus {b}: {x}'); rows.append(dict(condition=f'{nm}: {a} minus {b}', diff=x))
with open(f'results/{D}{PFX}_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=['condition', 'accuracy', 'diff']); w.writeheader(); w.writerows(rows)
