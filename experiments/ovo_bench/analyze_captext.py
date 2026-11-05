import json, glob, collections, numpy as np
def load(d):
    R = {}
    for f in glob.glob(f'results/{d}/p*.jsonl'):
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue
            R[r['id']] = r
    return R
O, H = load('lvb_captext_old'), load('lvb_captext_hr')
ids = sorted(set(O) & set(H)); print('questions', len(ids))
cor = lambda r, k: int(max(range(len(r['res'][k])), key=lambda i: r['res'][k][i]) == r['gt'])
vid = {i: O[i]['video'] for i in ids}; V = sorted(set(vid.values())); vix = {v: j for j, v in enumerate(V)}
rng = np.random.default_rng(0); BOOT = [rng.integers(0, len(V), len(V)) for _ in range(2000)]
def boot(d, s_):
    g = np.array([vix[vid[i]] for i in s_]); su = np.bincount(g, d, len(V)); cn = np.bincount(g, None, len(V))
    b = [su[ix].sum() / max(1, cn[ix].sum()) for ix in BOOT]; return np.percentile(b, [2.5, 97.5])
out = {}
print('q_only old %.1f hr %.1f' % (100 * np.mean([cor(O[i], 'q_only') for i in ids]), 100 * np.mean([cor(H[i], 'q_only') for i in ids])))
for c in ['ret12', 'all', 'evidence']:
    s_ = [i for i in ids if f'old:{c}' in O[i]['res'] and f'hr:{c}' in H[i]['res']]
    a = np.array([cor(O[i], f'old:{c}') for i in s_]); b = np.array([cor(H[i], f'hr:{c}') for i in s_]); d = (b - a).astype(float)
    lo, hi = boot(d, s_)
    to = np.mean([O[i]['ntok'][f'old:{c}'] for i in s_]); th = np.mean([H[i]['ntok'][f'hr:{c}'] for i in s_])
    out[c] = dict(n=len(s_), old=round(100 * a.mean(), 1), hr=round(100 * b.mean(), 1), diff=round(100 * d.mean(), 1), lo=round(100 * lo, 1), hi=round(100 * hi, 1), hr_only=int((d > 0).sum()), old_only=int((d < 0).sum()), tok_old=round(to), tok_hr=round(th))
    print(c, out[c])
# per task for 'all' and 'evidence'
T = collections.defaultdict(list)
for i in ids: T[O[i]['task']].append(i)
for t, s_ in sorted(T.items()):
    print(t, len(s_), ' '.join(f"{c}: {100*np.mean([cor(O[i], f'old:{c}') for i in s_ if f'old:{c}' in O[i]['res']]):.1f}->{100*np.mean([cor(H[i], f'hr:{c}') for i in s_ if f'hr:{c}' in H[i]['res']]):.1f}" for c in ['ret12', 'all', 'evidence']))
json.dump(out, open('results/lvb_captext_summary.json', 'w'), indent=1)
