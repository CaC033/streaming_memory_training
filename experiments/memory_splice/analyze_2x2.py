import json, glob, numpy as np, collections, csv
L = 'ABCDE'; rng = np.random.default_rng(0); items = {}
PFX = __import__('sys').argv[1] if len(__import__('sys').argv) > 1 else ''
for f in sorted(glob.glob(f'results/evrt5/{PFX}*.jsonl')):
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
for c in conds: v = [acc(r, a, c) for _, r, a in items]; v = [t for t in v if t is not None]; print(f'{c:120s} {np.mean(v):.3f}'); rows.append(dict(condition=c, accuracy=round(float(np.mean(v)), 4)))
W = ['original QA-only writer (4 units, fixed time)', 'fine-tuned with fixed time, 8 units', 'fine-tuned with boundary merging, 8 units']
G = {'time': 'eval grouping fixed time, 8 units', 'bound': 'eval grouping detected boundaries, 8 units'}
SUF = ['memory', 'memory + raw 448', 'memory + raw 448 without evidence details']
print('== boundary grouping minus fixed-time grouping, same writer')
for w in W:
    for s in SUF: x = boot(f'{w} | {G["bound"]}: {s}', f'{w} | {G["time"]}: {s}'); print(f'   {w} | {s}: {x}'); rows.append(dict(condition=f'{w}: boundary minus time grouping, {s}', diff=x))
print('== matched training and eval grouping: boundary-trained + boundary-eval minus time-trained + time-eval')
for s in SUF: x = boot(f'{W[2]} | {G["bound"]}: {s}', f'{W[1]} | {G["time"]}: {s}'); print(f'   {s}: {x}'); rows.append(dict(condition=f'matched boundary minus matched time, {s}', diff=x))
print('== fine-tuned minus original writer, same eval grouping')
for g in G.values():
    for w in W[1:]:
        for s in SUF: x = boot(f'{w} | {g}: {s}', f'{W[0]} | {g}: {s}'); print(f'   {w} | {g} | {s}: {x}'); rows.append(dict(condition=f'{w} minus original, {g}, {s}', diff=x))
print('== vs raw 576')
for w in W:
    for g in G.values():
        for a, b in [('memory + raw 448', 'raw 576'), ('memory + raw 448 without evidence details', 'raw 576 without evidence details'), ('memory', 'window only')]:
            x = boot(f'{w} | {g}: {a}', b); print(f'   {w} | {g} | {a} minus {b}: {x}'); rows.append(dict(condition=f'{w} | {g}: {a} minus {b}', diff=x))
with open(f'results/evrt5{PFX}_summary.csv', 'w', newline='') as f: w_ = csv.DictWriter(f, fieldnames=['condition', 'accuracy', 'diff']); w_.writeheader(); w_.writerows(rows)
