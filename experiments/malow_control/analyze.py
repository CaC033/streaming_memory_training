import json, glob, os, numpy as np
from scipy.stats import binomtest
X = os.environ['X']; R = f'{X}/results/full'
rows = {}
for m in ['orig', 'black', 'swap']:
    d = {}
    for f in glob.glob(f'{R}/{m}/part*/rank_0_predictions.jsonl'):
        for l in open(f):
            r = json.loads(l); d[r['id']] = r
    rows[m] = d
print({m: len(d) for m, d in rows.items()})
ids = sorted(set.intersection(*[set(d) for d in rows.values()]))
rt = {i: rows['orig'][i]['doc'].get('realtime') for i in ids}
task = {i: rows['orig'][i]['task'] for i in ids}
ok = {m: np.array([int(rows[m][i].get('pred_choice') == rows[m][i]['ground_truth']) for i in ids]) for m in rows}
pred = {m: [rows[m][i].get('pred_choice') for i in ids] for m in rows}
rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x, float); b = rng.choice(x, (10000, len(x))).mean(1); return f"{x.mean():+.3f} [{np.percentile(b,2.5):+.3f},{np.percentile(b,97.5):+.3f}]"
def mcn(a, b):
    n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
    return f"{n10} vs {n01}, p={p:.3g}"
def rep(name, sel):
    sel = np.array(sel)
    if sel.sum() < 5: return
    s = f"{name} n={sel.sum()} | " + ' '.join(f"{m} {ok[m][sel].mean():.3f}" for m in ok)
    s += f" | orig-black {ci(ok['orig'][sel]-ok['black'][sel])} ({mcn(ok['orig'][sel], ok['black'][sel])})"
    s += f" | orig-swap {ci(ok['orig'][sel]-ok['swap'][sel])} ({mcn(ok['orig'][sel], ok['swap'][sel])})"
    s += f" | same answer orig=black {np.mean([pred['orig'][k]==pred['black'][k] for k in np.where(sel)[0]]):.2f}, orig=swap {np.mean([pred['orig'][k]==pred['swap'][k] for k in np.where(sel)[0]]):.2f}"
    print(s)
rep('all', [True]*len(ids))
for t in ['EPM', 'HLD', 'ASI']: rep(t, [task[i] == t for i in ids])
for lo, hi in [(0, 60), (60, 180), (180, 400), (400, 1e9)]: rep(f'question time {lo}-{hi}s', [lo <= rt[i] < hi for i in ids])
print('subtask avg (paper-style mean of EPM/HLD/ASI):', {m: round(np.mean([ok[m][[task[i]==t for i in ids]].mean() for t in ['EPM','HLD','ASI']])*100, 1) for m in ok})
out = [dict(id=i, task=task[i], realtime=rt[i], gt=rows['orig'][i]['ground_truth'], **{f'pred_{m}': rows[m][i].get('pred_choice') for m in rows}, **{f'correct_{m}': int(ok[m][k]) for m in rows}) for k, i in enumerate(ids)]
json.dump(out, open(f'{X}/results/full_rows.json', 'w'))

