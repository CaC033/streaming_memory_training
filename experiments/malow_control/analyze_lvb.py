import json, glob, os, numpy as np
from scipy.stats import binomtest
X = os.environ['X']; meta = json.load(open(f'{X}/data/lvb_meta.json'))
C = ['text', 'base_last2s', 'orig', 'black', 'swap']; rows = {}
for cnd in C:
    d = {}
    for f in glob.glob(f'{X}/results/lvb/{cnd}/part*/rank_0_predictions.jsonl'):
        for l in open(f): r = json.loads(l); d[r['id']] = r
    rows[cnd] = d
print({c: len(v) for c, v in rows.items()})
ids = sorted(set.intersection(*[set(v) for v in rows.values()]))
ok = {c: np.array([int(rows[c][i].get('pred_choice') == rows[c][i]['ground_truth']) for i in ids]) for c in C}
pred = {c: [rows[c][i].get('pred_choice') for i in ids] for c in C}
rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x, float); b = rng.choice(x, (10000, len(x))).mean(1); return '%+.3f [%+.3f,%+.3f]' % (x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))
def mcn(a, b):
    n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum()); return '%d vs %d p=%.2g' % (n10, n01, binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1)
def rep(name, sel):
    sel = np.asarray(sel)
    if sel.sum() < 5: return
    s = f'{name} n={sel.sum()} | ' + ' '.join(f'{c} {ok[c][sel].mean():.3f}' for c in C)
    s += f" | orig-black {ci(ok['orig'][sel]-ok['black'][sel])} ({mcn(ok['orig'][sel], ok['black'][sel])}) | orig-swap {ci(ok['orig'][sel]-ok['swap'][sel])} ({mcn(ok['orig'][sel], ok['swap'][sel])})"
    s += f" | same answer orig=black {np.mean([pred['orig'][k]==pred['black'][k] for k in np.where(sel)[0]]):.2f} orig=swap {np.mean([pred['orig'][k]==pred['swap'][k] for k in np.where(sel)[0]]):.2f}"
    print(s)
rep('all', np.ones(len(ids), bool))
dist = np.array([meta[str(i)]['duration'] - meta[str(i)]['b'] for i in ids])
for lo, hi in [(0, 300), (300, 1200), (1200, 2400), (2400, 1e9)]: rep(f'evidence end to question {lo}-{hi}s', (dist >= lo) & (dist < hi))
for qt in ['key information retrieval', 'entity recognition', 'event understanding', 'reasoning', 'temporal grounding', 'summarization']:
    rep(qt, [qt in meta[str(i)]['qtype'] for i in ids])
hm = np.array(['how many' in rows['orig'][i]['doc']['question'].lower() for i in ids]); rep('how many', hm)
json.dump([dict(id=i, uid=meta[str(i)]['uid'], **{f'pred_{c}': pred[c][k] for c in C}, **{f'correct_{c}': int(ok[c][k]) for c in C}) for k, i in enumerate(ids)], open(f'{X}/results/lvb_rows.json', 'w'))

