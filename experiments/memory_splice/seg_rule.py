
import numpy as np, glob, json, sys, random, itertools
from collections import Counter, defaultdict
C = int(sys.argv[1]) if len(sys.argv) > 1 else 16
fs = sorted(glob.glob(f'results/segemb/c{C}_part*.npz')); assert len(fs) == 4, fs
D = [np.load(f) for f in fs]
emb = np.concatenate([d['emb'] for d in D]).astype(np.float32); vid = np.concatenate([d['video'] for d in D]); seg = np.concatenate([d['seg'] for d in D]); spl = np.concatenate([d['split'] for d in D]); LAY = D[0]['layers']
print('segments', len(vid), 'videos', len(set(vid)), 'chunk', C)
def comb2(n): return n * (n - 1) / 2
def ari(a, b):
    ct = Counter(zip(a, b)); A = Counter(a); B = Counter(b); n = len(a)
    s = sum(comb2(v) for v in ct.values()); sa = sum(comb2(v) for v in A.values()); sb = sum(comb2(v) for v in B.values())
    e = sa * sb / comb2(n); mx = (sa + sb) / 2
    return (s - e) / (mx - e) if mx != e else 1.0
def auc(pos, neg):
    x = np.concatenate([pos, neg]); r = x.argsort().argsort() + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
def prep(li, mu):
    X = emb[:, li] - mu; return X / np.linalg.norm(X, axis=1, keepdims=True)
tr = spl == 'train'; te = spl == 'test'
def make_streams(mask, n, nv=6, seed=0):
    rng = random.Random(seed); byv = defaultdict(list)
    for i in np.where(mask)[0]: byv[vid[i]].append(i)
    vs = [v for v, l in byv.items() if len(l) >= 2]
    for v in vs: byv[v].sort(key=lambda i: seg[i])
    out = []
    for _ in range(n):
        pick = rng.sample(vs, nv); visits = []
        for v in pick:
            l = byv[v]; h = (len(l) + 1) // 2; visits += [(v, 0, l[:h]), (v, 1, l[h:])]
        while True:
            rng.shuffle(visits)
            pos = {(v, k): j for j, (v, k, _) in enumerate(visits)}
            if all(pos[(v, 0)] + 1 < pos[(v, 1)] for v in pick): break
        idx = [i for _, _, l in visits for i in l]
        first2 = [visits[pos[(v, 1)]][2][0] for v in pick]
        out.append((idx, set(first2)))
    return out
def run_memory(X, idx, tn, ts):
    keys, cnt, lab = [], [], []
    for i in idx:
        x = X[i]
        if keys:
            sims = np.array([k @ x / np.linalg.norm(k) for k in keys]); j = int(sims.argmax()); s = sims[j]
        else: s = -9
        if s >= tn:
            lab.append(j)
            if s < ts: keys[j] = keys[j] + x; cnt[j] += 1   # merge: running sum (normalised at compare time)
        else:
            keys.append(x.copy()); cnt.append(1); lab.append(len(keys) - 1)
    return lab
def run_adjacent(X, idx, t):
    lab = [0]
    for a, b in zip(idx[:-1], idx[1:]):
        lab.append(lab[-1] if X[a] @ X[b] >= t else lab[-1] + 1)
    return lab
def score(streams, fn):
    A, P, Cm, R, NI, NT = [], [], [], [], [], []
    for idx, first2 in streams:
        lab = fn(idx); truth = [vid[i] for i in idx]
        A.append(ari(truth, lab))
        items = defaultdict(list); [items[l].append(t) for l, t in zip(lab, truth)]
        P.append(sum(Counter(v).most_common(1)[0][1] for v in items.values()) / len(lab))
        byt = defaultdict(list); [byt[t].append(l) for l, t in zip(lab, truth)]
        Cm.append(sum(Counter(v).most_common(1)[0][1] for v in byt.values()) / len(lab))
        ok = []
        for p, i in enumerate(idx):
            if i in first2:
                prev = [lab[q] for q in range(p) if truth[q] == vid[i]]
                ok.append(lab[p] == Counter(prev).most_common(1)[0][0])
        R.append(np.mean(ok)); NI.append(len(set(lab))); NT.append(len(set(truth)))
    return dict(ari=np.mean(A), purity=np.mean(P), completeness=np.mean(Cm), return_merge=np.mean(R), items_per_stream=np.mean(NI), true=np.mean(NT))
str_tr = make_streams(tr, 200, seed=1); str_te = make_streams(te, 300, seed=2)
res = {}
print('layer | pair AUC same-video vs other (test) | adjacent-rule test ARI | memory-rule test ARI')
for li, L in enumerate(LAY):
    mu = emb[tr, li].mean(0); X = prep(li, mu)
    rng = np.random.default_rng(0); ti = np.where(te)[0]
    byv = defaultdict(list); [byv[vid[i]].append(i) for i in ti]
    pos = np.array([X[a] @ X[b] for l in byv.values() for a, b in itertools.combinations(l, 2)])
    pa = rng.choice(ti, 20000); pb = rng.choice(ti, 20000); keep = vid[pa] != vid[pb]
    neg = np.einsum('ij,ij->i', X[pa[keep]], X[pb[keep]])
    grid = np.round(np.arange(-0.2, 0.96, 0.05), 3)
    best_a = max(grid, key=lambda t: score(str_tr, lambda idx: run_adjacent(X, idx, t))['ari'])
    best_m = max(((tn, ts) for tn in grid for ts in [0.99, 0.9, 0.8] if ts > tn), key=lambda p: score(str_tr, lambda idx: run_memory(X, idx, *p))['ari'])
    sa = score(str_te, lambda idx: run_adjacent(X, idx, best_a)); sm = score(str_te, lambda idx: run_memory(X, idx, *best_m))
    res[int(L)] = dict(auc=float(auc(pos, neg)), adj_thr=float(best_a), mem_thr=[float(x) for x in best_m], adjacent={k: float(v) for k, v in sa.items()}, memory={k: float(v) for k, v in sm.items()})
    print(L, '%.3f' % auc(pos, neg), 'adj thr %.2f ari %.3f ret %.2f items %.1f' % (best_a, sa['ari'], sa['return_merge'], sa['items_per_stream']), '| mem thr %s ari %.3f pur %.3f comp %.3f ret %.2f items %.1f/%.1f' % (best_m, sm['ari'], sm['purity'], sm['completeness'], sm['return_merge'], sm['items_per_stream'], sm['true']), flush=True)
json.dump(res, open(f'results/segrule_c{C}.json', 'w'), indent=1)
