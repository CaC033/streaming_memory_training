import json, glob, numpy as np, collections, csv
L = 'ABCD'; rng = np.random.default_rng(0)
def load(d):
    R = {}
    for f in sorted(glob.glob(f'results/{d}/p*.jsonl')):
        for l in open(f):
            x = json.loads(l)
            if x.get('kind') == 'q': R.setdefault(x['uid'], x)
    return R
G, C = load(__import__('sys').argv[1]), load('lvc'); M = {}
for f in sorted(glob.glob('results/lvm/part*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'q': M.setdefault(x['uid'], x)
pred = lambda x, c: int(np.argmax(x['res'][c]))
acc = lambda x, c: float(pred(x, c) == L.index(x['answer']))
print('== same condition, separate runs (raw 4096)')
for nm, A in [('lvc', C), ('lvm (earlier)', M)]:
    u = [k for k in G if k in A and 'raw 4096' in A[k]['res']]
    same = np.mean([pred(G[k], 'raw 4096') == pred(A[k], 'raw 4096') for k in u]); lp = np.mean([np.abs(np.array(G[k]['res']['raw 4096']) - np.array(A[k]['res']['raw 4096'])).max() for k in u])
    print(f'   lvg vs {nm}: n={len(u)} same prediction {same:.3f}, mean max |log-prob diff| {lp:.3f}, acc {np.mean([acc(G[k],"raw 4096") for k in u]):.3f} vs {np.mean([acc(A[k],"raw 4096") for k in u]):.3f}')
# GPU per video from logs is not recorded in results; report per-part
Q = list(G.values())
def boot(a, b):
    by = collections.defaultdict(list)
    for x in Q: by[x['video']].append(acc(x, a) - acc(x, b))
    ks = list(by); tot = np.array([sum(by[k]) for k in ks]); cnt = np.array([len(by[k]) for k in ks]); bs = []
    for _ in range(2000): i = rng.integers(0, len(ks), len(ks)); bs.append(tot[i].sum() / cnt[i].sum())
    return f'{tot.sum() / cnt.sum():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
print('== paired, video bootstrap'); rows = []
for c in sorted(Q[0]['res']):
    if 'memory' in c:
        for b in ['raw 4032', 'raw 4096']:
            s = boot(c, b); print(f'   {c} minus {b}: {s}'); rows.append(dict(condition=f'{c} minus {b}', diff=s))
    rows.append(dict(condition=c, accuracy=round(np.mean([acc(x, c) for x in Q]), 4)))
with open('results/' + __import__('sys').argv[1] + '_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=['condition', 'accuracy', 'diff']); w.writeheader(); w.writerows(rows)
