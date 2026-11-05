
import numpy as np, glob, json, sys, random, itertools
from collections import Counter, defaultdict
C = int(sys.argv[1]) if len(sys.argv) > 1 else 16
fs = sorted(glob.glob(f'results/segemb_bf/c{C}_part*.npz')); assert len(fs) == 2, fs
D = [np.load(f) for f in fs]
emb = np.concatenate([d['emb'] for d in D]).astype(np.float32); vid = np.concatenate([d['video'] for d in D]); seg = np.concatenate([d['seg'] for d in D]); cov = [json.loads(x) for d in D for x in d['cover']]; LAY = D[0]['layers']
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
part = np.array([v.split('_')[0] for v in vid])
tr = np.isin(part, ['P03','P04','P05','P06','P07','P08']); te = ~tr
act = np.array([max(c, key=c.get) if c else 'none' for c in cov])
print('videos', len(set(vid)), 'train parts videos', len(set(vid[tr])), 'test', len(set(vid[te])), 'mean chunks/video %.1f' % (len(vid)/len(set(vid))))
def make_streams(mask, n, nv=4, seed=0):
    rng = random.Random(seed); byv = defaultdict(list)
    for i in np.where(mask)[0]: byv[vid[i]].append(i)
    vs = [v for v, l in byv.items() if len(l) >= 2]
    for v in vs: byv[v].sort(key=lambda i: seg[i])
    byp = defaultdict(list); [byp[v.split('_')[0]].append(v) for v in vs]
    ps = [p for p, l in byp.items() if len(l) >= nv]
    out = []
    for _ in range(n):
        pick = rng.sample(byp[rng.choice(ps)], nv); visits = []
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
def score_lab(seqs, fn):
    A, NI, NT = [], [], []
    for idx in seqs:
        lab = fn(idx); truth = [act[i] for i in idx]; A.append(ari(truth, lab)); NI.append(len(set(lab))); NT.append(len(set(truth)))
    return dict(ari=np.mean(A), items=np.mean(NI), true=np.mean(NT))
vseq = defaultdict(list); [vseq[vid[i]].append(i) for i in range(len(vid))]
for v in vseq: vseq[v].sort(key=lambda i: seg[i])
vtr = [l for v, l in vseq.items() if tr[l[0]] and len(l) >= 3]; vte = [l for v, l in vseq.items() if te[l[0]] and len(l) >= 3]
res = {}
grid = np.round(np.arange(-0.2, 0.96, 0.05), 3)
print('layer | AUC same-dish vs other dish, same person | AUC same action vs other action, same video, non-adjacent | interleaved dishes: adjacent ARI / memory ARI, return | within-video actions: adjacent ARI / memory ARI')
for li, L in enumerate(LAY):
    mu = emb[tr, li].mean(0); X = prep(li, mu); ti = np.where(te)[0]
    pos, neg, pa, na = [], [], [], []
    for a, b in itertools.combinations(ti, 2):
        if part[a] != part[b]: continue
        s = X[a] @ X[b]
        if vid[a] == vid[b]:
            pos.append(s)
            if abs(int(seg[a]) - int(seg[b])) > 1: (pa if act[a] == act[b] else na).append(s)
        else: neg.append(s)
    auc_d = auc(np.array(pos), np.array(neg)); auc_a = auc(np.array(pa), np.array(na)) if pa and na else float('nan')
    ba = max(grid, key=lambda t: score(str_tr, lambda idx: run_adjacent(X, idx, t))['ari'])
    bm = max(((tn, ts) for tn in grid for ts in [0.99, 0.9, 0.8] if ts > tn), key=lambda p: score(str_tr, lambda idx: run_memory(X, idx, *p))['ari'])
    sa = score(str_te, lambda idx: run_adjacent(X, idx, ba)); sm = score(str_te, lambda idx: run_memory(X, idx, *bm))
    wa_t = max(grid, key=lambda t: score_lab(vtr, lambda idx: run_adjacent(X, idx, t))['ari'])
    wm_t = max(((tn, ts) for tn in grid for ts in [0.99, 0.9] if ts > tn), key=lambda p: score_lab(vtr, lambda idx: run_memory(X, idx, *p))['ari'])
    wa = score_lab(vte, lambda idx: run_adjacent(X, idx, wa_t)); wm = score_lab(vte, lambda idx: run_memory(X, idx, *wm_t))
    res[int(L)] = dict(auc_dish=float(auc_d), auc_action=float(auc_a), n_action_pairs=[len(pa), len(na)], dish_adjacent={k: float(v) for k, v in sa.items()}, dish_memory={k: float(v) for k, v in sm.items()}, dish_thr=[float(ba), [float(x) for x in bm]], act_adjacent={k: float(v) for k, v in wa.items()}, act_memory={k: float(v) for k, v in wm.items()}, act_thr=[float(wa_t), [float(x) for x in wm_t]])
    print(L, '%.3f' % auc_d, '%.3f (%d/%d)' % (auc_a, len(pa), len(na)), '| dish adj %.3f mem %.3f pur %.3f comp %.3f ret %.2f items %.1f/%.1f' % (sa['ari'], sm['ari'], sm['purity'], sm['completeness'], sm['return_merge'], sm['items_per_stream'], sm['true']), '| act adj %.3f (items %.1f) mem %.3f (items %.1f) true %.1f' % (wa['ari'], wa['items'], wm['ari'], wm['items'], wm['true']), flush=True)
json.dump(res, open(f'results/bfrule_c{C}.json', 'w'), indent=1)
