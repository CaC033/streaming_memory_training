"""Summarise eval_c4 outputs: results/c4ev_<name>/part*.jsonl (twins deduplicated by qid). Paired bootstrap over questions."""
import json, glob, sys, os, numpy as np
names = sys.argv[1:] or sorted(os.path.basename(d)[5:] for d in glob.glob('results/c4ev_*'))
L = 'ABCDE'; rng = np.random.default_rng(0)
def load(n):
    R = {}
    for f in sorted(glob.glob(f'results/c4ev_{n}/part*.jsonl')):
        for l in open(f):
            x = json.loads(l); R.setdefault(x['qid'], x)
    return R
def acc(x, c, d): v = x['res'][d].get(c); return None if v is None else float(int(np.argmax(v)) == L.index(x['answer']))
def paired(R, a, b, B=2000):
    qs = sorted(R); per = []
    for q in qs:
        xs = [acc(R[q], a, d) - acc(R[q], b, d) for d in R[q]['res'] if acc(R[q], a, d) is not None and acc(R[q], b, d) is not None]
        if xs: per.append(np.mean(xs))
    per = np.array(per); bs = [rng.choice(per, len(per)).mean() for _ in range(B)]
    return per.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(per)
CONDS = ['full KV', 'window only', 'raw 512, balanced by chunk', 'raw 512, balanced by segment', 'memory', 'memory + raw 512, balanced by segment',
         'memory + raw 512, balanced by chunk', 'other video memory + raw 512, balanced by segment', 'raw 1024, balanced by chunk', 'raw 1024, balanced by segment',
         'memory + raw 1024, balanced by segment', 'memory + raw 1024, balanced by chunk']
COMP = [('memory + raw 512, balanced by segment', 'raw 512, balanced by chunk'), ('memory + raw 512, balanced by segment', 'raw 512, balanced by segment'),
        ('memory + raw 512, balanced by segment', 'other video memory + raw 512, balanced by segment'), ('raw 512, balanced by segment', 'raw 512, balanced by chunk'),
        ('memory + raw 1024, balanced by segment', 'raw 1024, balanced by chunk'), ('memory', 'window only')]
rows = []; ALL = {}
for n in names:
    R = load(n); ALL[n] = R
    if not R: continue
    pos = [(q, d) for q in R for d in R[q]['res']]; row = dict(run=n, questions=len(R), positions=len(pos))
    for c in CONDS:
        v = [acc(R[q], c, d) for q, d in pos]; v = [x for x in v if x is not None]; row[c] = round(float(np.mean(v)), 4) if v else None
    for a, b in COMP:
        m, lo, hi, k = paired(R, a, b); row[f'{a} minus {b}'] = f'{m:+.3f} [{lo:+.3f}, {hi:+.3f}]'
    rows.append(row); print(f"== {n}: questions {row['questions']} positions {row['positions']}")
    for c in CONDS: print(f'   {c:55s} {row[c]}')
    for a, b in COMP: print(f'   {a} minus {b}: {row[f"{a} minus {b}"]}')
def cross(a, b, c):
    if a not in ALL or b not in ALL: return
    A, Bq = ALL[a], ALL[b]; qs = sorted(set(A) & set(Bq)); per = []
    for q in qs:
        xs = [acc(A[q], c, d) - acc(Bq[q], c, d) for d in A[q]['res'] if d in Bq[q]['res'] and acc(A[q], c, d) is not None and acc(Bq[q], c, d) is not None]
        if xs: per.append(np.mean(xs))
    if not per: return
    per = np.array(per); bs = [rng.choice(per, len(per)).mean() for _ in range(2000)]
    s = f'{a} minus {b}, {c}: {per.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (n={len(per)})'; print(s); rows.append(dict(run=f'{a} minus {b}', condition=c, diff=s))
for c in ['memory + raw 512, balanced by segment', 'memory']:
    for b in ['c4_time_exact', 'c4_single_exact', 'c4_sem_avg', 'base_exact']: cross('c4_sem_exact', b, c)
import csv
keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'run', k))
with open('results/c4ev_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
