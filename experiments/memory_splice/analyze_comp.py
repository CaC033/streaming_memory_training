import json, glob, numpy as np, csv, collections, sys
L = 'ABCDE'; rng = np.random.default_rng(0); mode = sys.argv[1]   # lvc or evc
items = []   # (cluster, res dict, answer)
for f in sorted(glob.glob(f'results/{mode}/p*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        if mode.startswith('lv'):
            if x.get('kind') == 'q': items.append((x['video'], x['res'], x['answer'], x['uid']))
        else:
            for d, r in x['res'].items(): items.append((x['qid'], r, x['answer'], f"{x['qid']}|{d}"))
seen = {}; [seen.setdefault(u, (c, r, a)) for c, r, a, u in items]; items = list(seen.values())
print(mode, 'items', len(items), 'clusters', len({c for c, _, _ in items}))
def acc(r, a, c): v = r.get(c); return None if not isinstance(v, list) else float(int(np.argmax(v)) == L.index(a))
def boot(a, b):
    by = collections.defaultdict(list)
    for cl, r, an in items:
        u, w = acc(r, an, a), acc(r, an, b)
        if u is not None and w is not None: by[cl].append(u - w)
    ks = list(by); tot = np.array([sum(by[k]) for k in ks]); cnt = np.array([len(by[k]) for k in ks]); bs = []
    for _ in range(2000): i = rng.integers(0, len(ks), len(ks)); bs.append(tot[i].sum() / cnt[i].sum())
    return f'{tot.sum() / cnt.sum():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
conds = sorted({c for _, r, _ in items for c in r if isinstance(r[c], list)}); rows = []
for c in conds:
    v = [acc(r, a, c) for _, r, a in items]; v = [t for t in v if t is not None]; print(f'{c:85s} {np.mean(v):.3f} (n={len(v)})'); rows.append(dict(condition=c, accuracy=round(float(np.mean(v)), 4), n=len(v)))
print('== paired differences, cluster bootstrap')
for suf in ['', ' without evidence details']:
    for c in conds:
        if 'memory + raw' in c and c.endswith(suf) and (suf or 'without' not in c):
            capr = c.split('raw ')[-1].split(' ')[0]; base = [f'raw {capr}{suf}'] + [b for b in conds if b.startswith('raw ') and b.endswith(suf) and b.split(' ')[1] != capr and (suf or 'without' not in b)]
            if 'complementary' in c: base.append(c.replace('complementary', 'overlapping'))
            for b in base:
                s = boot(c, b); print(f'   {c} minus {b}: {s}'); rows.append(dict(condition=f'{c} minus {b}', diff=s))
with open(f'results/{mode}_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=['condition', 'accuracy', 'n', 'diff']); w.writeheader(); w.writerows(rows)
