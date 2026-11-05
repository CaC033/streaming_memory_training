import json, glob, numpy as np, csv
L = 'ABCDE'; rng = np.random.default_rng(0)
RUNS = {'cosine threshold (c6ev_c6_sem)': 'results/c6ev_c6_sem', 'fixed-time units': 'results/orc_time', 'merge cost, all layers': 'results/orc_oracle_all', 'merge cost, deep layers': 'results/orc_oracle_deep'}
def load(d):
    R = {}
    for f in sorted(glob.glob(d + '/part*.jsonl')):
        for l in open(f): x = json.loads(l); R.setdefault(x['qid'], x)
    return R
def acc(x, c, d): v = x['res'][d].get(c); return None if v is None or not isinstance(v, list) else float(int(np.argmax(v)) == L.index(x['answer']))
def ci(per):
    per = np.array(per); bs = [rng.choice(per, len(per)).mean() for _ in range(2000)]; return f'{per.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
ALIAS = {'raw 512': ['raw 512', 'raw 512, balanced by chunk'], 'memory + raw 512': ['memory + raw 512', 'memory + raw 512, balanced by chunk']}
def get(x, c, d):
    for k in ALIAS.get(c, [c]):
        a = acc(x, k, d)
        if a is not None: return a
    return None
C = ['full KV', 'window only', 'memory', 'raw 512', 'memory + raw 512', 'raw 512 without evidence details', 'memory + raw 512 without evidence details', 'other video memory + raw 512 without evidence details']
COMP = [('memory + raw 512 without evidence details', 'raw 512 without evidence details'), ('memory + raw 512 without evidence details', 'other video memory + raw 512 without evidence details'),
        ('memory + raw 512', 'raw 512'), ('memory', 'window only')]
A = {n: load(d) for n, d in RUNS.items()}; rows = []
for n, R in A.items():
    if not R: print('==', n, 'no results'); continue
    pos = [(q, d) for q in R for d in R[q]['res']]; row = dict(run=n, questions=len(R))
    print(f'== {n}: questions {len(R)} positions {len(pos)}')
    for c in C:
        v = [get(R[q], c, d) for q, d in pos]; v = [x for x in v if x is not None]; row[c] = round(float(np.mean(v)), 4) if v else None; print(f'   {c:58s} {row[c]}')
    for a, b in COMP:
        per = [np.mean(xs) for q in R for xs in [[get(R[q], a, d) - get(R[q], b, d) for d in R[q]['res'] if get(R[q], a, d) is not None and get(R[q], b, d) is not None]] if xs]
        row[f'{a} minus {b}'] = ci(per) if per else None; print(f'   {a} minus {b}: {row[f"{a} minus {b}"]}')
    rt = [R[q]['res'][d].get('routing') for q, d in pos]; rt = [r for r in rt if r]
    if rt:
        g = lambda k: [r[k] for r in rt if r.get(k) is not None]
        row.update(ari=np.mean(g('ari')), visits_same_item=np.mean(g('visits_share_item')), evidence_item_purity=np.mean(g('ev_item_purity')), largest_item=np.mean([r['sizes'][0] for r in rt]))
        print(f"   routing: ARI vs source video {row['ari']:.3f} | evidence visits in same item {row['visits_same_item']:.3f} | evidence item purity {row['evidence_item_purity']:.3f} | largest item {row['largest_item']:.1f} chunks | sizes e.g. {rt[0]['sizes']}")
    rows.append(row)
base = 'fixed-time units'
for n in A:
    if n == base or not A[n] or not A[base]: continue
    for c in ['memory + raw 512 without evidence details', 'memory', 'memory + raw 512']:
        per = []
        for q in set(A[n]) & set(A[base]):
            xs = [get(A[n][q], c, d) - get(A[base][q], c, d) for d in A[n][q]['res'] if d in A[base][q]['res'] and get(A[n][q], c, d) is not None and get(A[base][q], c, d) is not None]
            if xs: per.append(np.mean(xs))
        if per: s = ci(per); print(f'{n} minus {base}, {c}: {s} (n={len(per)})'); rows.append(dict(run=f'{n} minus {base}', condition=c, diff=s))
keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'run', k))
with open('results/orc_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
