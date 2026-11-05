import json, glob, sys, numpy as np, collections, csv
L = 'ABCDE'; rng = np.random.default_rng(0); D = sys.argv[1] if len(sys.argv) > 1 else 'evrt'; PFX = sys.argv[2] if len(sys.argv) > 2 else ''; items = {}; routes = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sorted(glob.glob(f'results/{D}/{PFX}*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        for d, r in x['res'].items(): items.setdefault(f"{x['qid']}|{d}", (x['qid'], r, x['answer']))
        for d, rr in x.get('route', {}).items():
            for nm, v in rr.items():
                for k in ['cov', 'pur']: routes[nm][k].append(v[k])
                if v['visits_same'] is not None: routes[nm]['visits_same'].append(v['visits_same'])
                routes[nm]['largest'].append(v['sizes'][0] / sum(v['sizes']))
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
print('== routing metrics at ask time (evidence unit = unit holding most evicted evidence chunks)')
for nm, v in routes.items(): print(f'   {nm:80s} ' + ' '.join(f'{k} {np.mean(x):.3f}' for k, x in v.items()))
names = sorted({c.rsplit(': memory', 1)[0] for c in conds if ': memory' in c})
def base_of(nm):
    for k in ['4', '8', '16']:
        if nm.endswith(f', {k} units'): return f'fixed time, {k} units'
    return 'fixed time'
def cap_of(nm): return [c.split('memory + raw ')[1] for c in conds if c.startswith(nm + ': memory + raw ') and 'without' not in c][0]
print('== each rule minus fixed time with the same number of units (same stream, same compressor)')
for nm in names:
    bs = base_of(nm)
    if nm == bs or bs not in names: continue
    cp = cap_of(nm)
    for suf in ['memory', f'memory + raw {cp}', f'memory + raw {cp} without evidence details']:
        s_ = boot(f'{nm}: {suf}', f'{bs}: {suf}'); print(f'   {nm} | {suf}: {s_}'); rows.append(dict(condition=f'{nm} minus {bs}, {suf}', diff=s_))
print('== each rule vs raw 576 (same total) and memory vs window only')
for nm in names:
    cp = cap_of(nm)
    for a_, b_ in [(f'memory + raw {cp}', 'raw 576'), (f'memory + raw {cp} without evidence details', 'raw 576 without evidence details'), ('memory', 'window only')]:
        s_ = boot(f'{nm}: {a_}', b_); print(f'   {nm} | {a_} minus {b_}: {s_}'); rows.append(dict(condition=f'{nm}: {a_} minus {b_}', diff=s_))
with open(f'results/{D}{PFX}_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=['condition', 'accuracy', 'diff']); w.writeheader(); w.writerows(rows)
