import json, glob, numpy as np, csv
L = 'ABCDE'; rng = np.random.default_rng(0); out = []; ROWS = {}
for name in ['c_mem', 'r_cosine', 'r_fifo', 'r_single']:
    R = {}
    for f in sorted(glob.glob(f'results/cr_{name}/part*.jsonl')):
        for l in open(f):
            x = json.loads(l); R.setdefault(x['qid'], x)
    rows = []
    for x in R.values():
        for d, r in x['res'].items():
            if not r.get('evidence fully evicted'): continue
            rows.append(dict(qid=x['qid'], d=d, **{k: float(L[int(np.argmax(v))] == x['answer']) for k, v in r.items() if isinstance(v, list)}))
    ROWS[name] = rows
    def boot(a, b):
        by = {}
        for r in rows: by.setdefault(r['qid'], []).append(r[a] - r[b])
        ks = list(by); e = float(np.mean([v for k in ks for v in by[k]]))
        bs = [np.mean(np.concatenate([by[k] for k in rng.choice(ks, len(ks))])) for _ in range(3000)]
        return f'{e:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
    if not rows: continue
    acc = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ['full KV', 'window only', 'trained memory', 'raw 5%', 'trained memory + raw 5%']}
    d1 = boot('trained memory', 'window only'); d2 = boot('trained memory + raw 5%', 'raw 5%')
    print(f'{name:10s} questions {len(R)} positions {len(rows)} | ' + ' '.join(f'{k} {v:.3f}' for k, v in acc.items()) + f' | memory - window {d1} | memory+raw - raw {d2}')
    out.append(dict(checkpoint=name, questions=len(R), positions=len(rows), **acc, memory_minus_window=d1, memory_plus_raw_minus_raw=d2))
def cross(a, b, key):
    A = {(r['qid'], r['d']): r[key] for r in ROWS.get(a, [])}; B = {(r['qid'], r['d']): r[key] for r in ROWS.get(b, [])}; ks = sorted(set(A) & set(B))
    if not ks: return 'n/a'
    by = {}
    for k in ks: by.setdefault(k[0], []).append(A[k] - B[k])
    q = list(by); e = float(np.mean([v for k in q for v in by[k]])); bs = [np.mean(np.concatenate([by[k] for k in rng.choice(q, len(q))])) for _ in range(3000)]
    return f'{e:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (n={len(ks)})'
for key in ['trained memory', 'trained memory + raw 5%']:
    for b in ['r_fifo', 'r_single']:
        s = cross('r_cosine', b, key); print(f'semantic merging (r_cosine) minus {b}, {key}: {s}'); out.append(dict(checkpoint=f'r_cosine minus {b}', memory_minus_window=key, memory_plus_raw_minus_raw=s))
keys = sorted({k for r in out for k in r}, key=lambda k: (k != 'checkpoint', k))
with open('results/cr_summary.csv', 'w') as fo:
    w = csv.DictWriter(fo, fieldnames=keys); w.writeheader(); w.writerows(out)
