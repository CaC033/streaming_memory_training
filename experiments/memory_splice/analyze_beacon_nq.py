import json, glob, numpy as np, csv, sys
DIR = sys.argv[1] if len(sys.argv) > 1 else 'results/beacon_nq'
R = {}
for f in sorted(glob.glob(f'{DIR}/part*.jsonl')):
    for l in open(f):
        x = json.loads(l); R.setdefault(x['qid'], x)
rows = []; L = 'ABCDE'
for x in R.values():
    for d, r in x['res'].items():
        if 'skip' in r or 'full KV' not in r: continue
        rows.append(dict(qid=x['qid'], d=d, ans=x['answer'], **{k: L[int(np.argmax(v))] == x['answer'] for k, v in r.items() if k != 'counts'}, counts=r['counts']))
conds = list(dict.fromkeys(k for r in rows for k in r if k not in ('qid', 'd', 'ans', 'counts')))
mdep = [r for r in rows if r['full KV'] and not r['window only']]
print('positions', len(rows), 'questions', len(R), 'memory-dependent (full right, window wrong)', len(mdep))
print('mean beacons', np.mean([r['counts']['beacons'] for r in rows]), 'mean raw 5%', np.mean([r['counts']['raw5'] for r in rows]))
qids = sorted({r['qid'] for r in rows}); rng = np.random.default_rng(0)
def boot(a, b, rs):
    by = {}
    for r in rs:
        if a in r and b in r: by.setdefault(r['qid'], []).append(float(r[a]) - float(r[b]))
    ks = list(by); vals = [np.mean(by[k]) for k in ks]; e = float(np.mean([v for k in ks for v in by[k]]))
    bs = [np.mean(np.concatenate([by[k] for k in rng.choice(ks, len(ks))])) for _ in range(3000)]
    return e, *np.percentile(bs, [2.5, 97.5])
out = []
for name, rs in [('all', rows), ('memory-dependent', mdep)]:
    print('==', name, len(rs))
    for c in conds:
        acc = np.mean([r[c] for r in rs if c in r]); line = f'  {c:45s} {acc:.3f}'
        row = dict(subset=name, condition=c, accuracy=round(acc, 4))
        for b in ['window only', 'beacons, untrained (summary-prompt init)', 'raw later-use, same count as beacons', 'raw later-use 5%']:
            if c in ('beacons, trained', 'raw later-use 5% + beacons', 'beacons of another sample') and c != b:
                e, lo, hi = boot(c, b, rs); line += f' | minus {b}: {e:+.3f} [{lo:+.3f}, {hi:+.3f}]'; row[f'minus {b}'] = f'{e:+.3f} [{lo:+.3f}, {hi:+.3f}]'
        print(line); out.append(row)
keys = sorted({k for r in out for k in r}, key=lambda k: (k not in ('subset', 'condition', 'accuracy'), k))
with open(f'{DIR}_summary.csv', 'w') as fo:
    w = csv.DictWriter(fo, fieldnames=keys); w.writeheader(); w.writerows(out)
