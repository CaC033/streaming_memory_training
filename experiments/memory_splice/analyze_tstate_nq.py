import json, glob, numpy as np, csv
R = {}
for f in sorted(glob.glob('results/tstate_nq/part*.jsonl')):
    for l in open(f):
        x = json.loads(l); R.setdefault(x['qid'], x)
L = 'ABCDE'; rows = []
for x in R.values():
    for d, r in x['res'].items():
        if 'skip' in r or 'trained state, window only' not in r: continue
        rows.append(dict(qid=x['qid'], **{k: float(L[int(np.argmax(v))] == x['answer']) for k, v in r.items() if isinstance(v, list)}))
conds = list(dict.fromkeys(k for r in rows for k in r if k != 'qid'))
md = [r for r in rows if r['base model, full KV'] and not r['base model, window only']]
rng = np.random.default_rng(0)
def boot(a, b, rs):
    by = {}
    for r in rs: by.setdefault(r['qid'], []).append(r[a] - r[b])
    ks = list(by); e = float(np.mean([v for k in ks for v in by[k]]))
    bs = [np.mean(np.concatenate([by[k] for k in rng.choice(ks, len(ks))])) for _ in range(3000)]
    return e, *np.percentile(bs, [2.5, 97.5])
out = []
print('positions', len(rows), 'questions', len(R), 'memory-dependent', len(md))
for name, rs in [('all', rows), ('memory-dependent (full KV right, window wrong)', md)]:
    print('==', name, len(rs))
    for c in conds:
        a = np.mean([r[c] for r in rs]); print(f'  {c:45s} {a:.3f}'); out.append(dict(subset=name, comparison=c, value=round(a, 4)))
    for a, b in [('trained state, window only', 'trained state, state cleared'), ('base model, window + raw 5%', 'base model, window only'),
                 ('trained state, window + raw 5%', 'base model, window + raw 5%'), ('trained state, window + raw 5%', 'trained state, state cleared + raw 5%'),
                 ('base model, window + raw 5%', 'base model, state cleared + raw 5%'), ('trained state, window + raw 5%', 'trained state, window only')]:
        e, lo, hi = boot(a, b, rs); print(f'  {a} minus {b}: {e:+.3f} [{lo:+.3f}, {hi:+.3f}]'); out.append(dict(subset=name, comparison=f'{a} minus {b}', value=f'{e:+.3f} [{lo:+.3f}, {hi:+.3f}]'))
with open('results/tstate_nq_summary.csv', 'w') as fo:
    w = csv.DictWriter(fo, fieldnames=['subset', 'comparison', 'value']); w.writeheader(); w.writerows(out)
