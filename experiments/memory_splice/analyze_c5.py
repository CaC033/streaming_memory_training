"""Summarise results/c5ev_<run>: value of the general memory when the evidence chunks' raw details are lost."""
import json, glob, sys, os, csv, numpy as np
names = sys.argv[1:] or ['base_exact', 'c4_sem_exact', 'c4_time_exact', 'c5_sem', 'c5_time']
L = 'ABCDE'; rng = np.random.default_rng(0); PRE = os.environ.get('PRE', 'c5ev')
def load(n):
    R = {}
    for f in sorted(glob.glob(f'results/{PRE}_{n}/part*.jsonl')):
        for l in open(f): x = json.loads(l); R.setdefault(x['qid'], x)
    return R
def acc(x, c, d): v = x['res'][d].get(c); return None if v is None else float(int(np.argmax(v)) == L.index(x['answer']))
def ci(per):
    per = np.array(per); bs = [rng.choice(per, len(per)).mean() for _ in range(2000)]
    return f'{per.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
def paired(R, a, b):
    per = []
    for q in R:
        xs = [acc(R[q], a, d) - acc(R[q], b, d) for d in R[q]['res'] if acc(R[q], a, d) is not None and acc(R[q], b, d) is not None]
        if xs: per.append(np.mean(xs))
    return ci(per) if per else 'n/a'
C = ['full KV', 'window only', 'memory', 'raw 512, balanced by chunk', 'memory + raw 512, balanced by chunk',
     'raw 512 without evidence details', 'memory + raw 512 without evidence details', 'other video memory + raw 512 without evidence details',
     'raw 1024 without evidence details', 'memory + raw 1024 without evidence details']
COMP = [('memory + raw 512 without evidence details', 'raw 512 without evidence details'),
        ('memory + raw 512 without evidence details', 'other video memory + raw 512 without evidence details'),
        ('memory + raw 1024 without evidence details', 'raw 1024 without evidence details'),
        ('memory + raw 512, balanced by chunk', 'raw 512, balanced by chunk'), ('memory', 'window only'),
        ('raw 512, balanced by chunk', 'raw 512 without evidence details')]
rows = []; ALL = {}
for n in names:
    R = load(n); ALL[n] = R
    if not R: print('==', n, 'no results'); continue
    pos = [(q, d) for q in R for d in R[q]['res']]; row = dict(run=n, questions=len(R), positions=len(pos))
    print(f'== {n}: questions {len(R)} positions {len(pos)}; mean evidence tokens in raw 512: {np.mean([R[q]["res"][d]["n"].get("ev_raw512", np.nan) for q, d in pos]):.1f}')
    for c in C:
        v = [acc(R[q], c, d) for q, d in pos]; v = [x for x in v if x is not None]; row[c] = round(float(np.mean(v)), 4) if v else None; print(f'   {c:58s} {row[c]}')
    for a, b in COMP: row[f'{a} minus {b}'] = paired(R, a, b); print(f'   {a} minus {b}: {row[f"{a} minus {b}"]}')
    rows.append(row)
def cross(a, b, c):
    if not ALL.get(a) or not ALL.get(b): return
    A, B = ALL[a], ALL[b]; per = []
    for q in set(A) & set(B):
        xs = [acc(A[q], c, d) - acc(B[q], c, d) for d in A[q]['res'] if d in B[q]['res'] and acc(A[q], c, d) is not None and acc(B[q], c, d) is not None]
        if xs: per.append(np.mean(xs))
    if per: s = f'{a} minus {b}, {c}: {ci(per)} (n={len(per)})'; print(s); rows.append(dict(run=f'{a} minus {b}', condition=c, diff=ci(per)))
for c in ['memory + raw 512 without evidence details', 'memory', 'memory + raw 512, balanced by chunk']:
    for i in range(len(names)):
        for j in range(i + 1, len(names)): cross(names[j], names[i], c)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'run', k))
with open(f'results/{PRE}_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
