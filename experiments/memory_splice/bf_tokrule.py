
import numpy as np, glob, json, sys, random, itertools
from collections import Counter, defaultdict
C = int(sys.argv[1]); L = int(sys.argv[2])
TRP = ['P03','P04','P05','P06','P07','P08']
DAT = {}
for f in sorted(glob.glob(f'results/bf_tok/P*_c{C}.npz')):
    d = np.load(f); P = f.split('/')[-1].split('_')[0]
    cov = [json.loads(x) for x in d['cover']]
    DAT[P] = dict(cv=d[f'cov_L{L}'].astype(np.float32), mean=d[f'mean_L{L}'], nt=d['ntok'], vid=d['video'], seg=d['seg'],
                  act=np.array([max(c, key=c.get) if c else 'none' for c in cov]), pur=np.array([max(c.values()) / sum(c.values()) if c else 0 for c in cov]))
print('chunk', C, 'layer', L, 'participants', len(DAT))
def comb2(n): return n * (n - 1) / 2
def ari(a, b):
    ct = Counter(zip(a, b)); A = Counter(a); B = Counter(b); n = len(a)
    s = sum(comb2(v) for v in ct.values()); sa = sum(comb2(v) for v in A.values()); sb = sum(comb2(v) for v in B.values())
    e = sa * sb / comb2(n); mx = (sa + sb) / 2
    return (s - e) / (mx - e) if mx != e else 1.0
def auc(pos, neg):
    x = np.concatenate([pos, neg]); r = x.argsort().argsort() + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
def tok_score(D, members, b, tt):
    m = D['cv'][members, b, :D['nt'][b]].max(0)
    return (m >= tt).mean() if tt is not None else m.mean()
def run_token(D, idx, tt, th):
    items, lab = [], []
    for b in idx:
        if items:
            sc = [tok_score(D, it, b, tt) for it in items]; j = int(np.argmax(sc)); s = sc[j]
        else: s = -9
        if s >= th: items[j].append(b); lab.append(j)
        else: items.append([b]); lab.append(len(items) - 1)
    return lab
def run_cos(D, idx, th):
    keys, lab = [], []
    for b in idx:
        x = D['mean'][b]
        if keys:
            sims = [k @ x / np.linalg.norm(k) for k in keys]; j = int(np.argmax(sims)); s = sims[j]
        else: s = -9
        if s >= th: keys[j] = keys[j] + x; lab.append(j)
        else: keys.append(x.copy()); lab.append(len(keys) - 1)
    return lab
def run_adj(D, idx, th):
    lab = [0]
    for a, b in zip(idx[:-1], idx[1:]): lab.append(lab[-1] if D['mean'][a] @ D['mean'][b] >= th else lab[-1] + 1)
    return lab
def streams(parts, n, seed, nv=4):
    rng = random.Random(seed); out = []
    ok = [P for P in parts if len(set(DAT[P]['vid'])) >= nv]
    for _ in range(n):
        P = rng.choice(ok); D = DAT[P]; byv = defaultdict(list)
        for i, v in enumerate(D['vid']): byv[v].append(i)
        vs = [v for v, l in byv.items() if len(l) >= 2]; pick = rng.sample(vs, nv); visits = []
        for v in pick:
            l = sorted(byv[v], key=lambda i: D['seg'][i]); h = (len(l) + 1) // 2; visits += [(v, 0, l[:h]), (v, 1, l[h:])]
        while True:
            rng.shuffle(visits); pos = {(v, k): j for j, (v, k, _) in enumerate(visits)}
            if all(pos[(v, 0)] + 1 < pos[(v, 1)] for v in pick): break
        out.append((P, [i for _, _, l in visits for i in l], [D['vid'][i] for _, _, l in visits for i in l]))
    return out
def videos(parts):
    out = []
    for P in parts:
        D = DAT[P]; byv = defaultdict(list)
        for i, v in enumerate(D['vid']): byv[v].append(i)
        for v, l in byv.items():
            l = sorted(l, key=lambda i: D['seg'][i])
            if len(l) >= 3: out.append((P, l, [D['act'][i] for i in l]))
    return out
def evaluate(seqs, fn):
    return float(np.mean([ari(t, fn(DAT[P], idx)) for P, idx, t in seqs])), float(np.mean([len(set(fn(DAT[P], idx))) for P, idx, t in seqs]))
trp = [P for P in DAT if P in TRP]; tep = [P for P in DAT if P not in TRP]
S_tr, S_te = streams(trp, 80, 1), streams(tep, 200, 2); V_tr, V_te = videos(trp), videos(tep)
grid = np.round(np.arange(-0.2, 0.96, 0.05), 3); TT = [0.6, 0.7, 0.8, None]; TH = np.round(np.arange(0.1, 1.0, 0.1), 3)
out = {}
for name, Str, Ste in [('interleaved dishes', S_tr, S_te), ('actions within one video', V_tr, V_te)]:
    rows = {}
    t = max(grid, key=lambda t: evaluate(Str, lambda D, i: run_adj(D, i, t))[0]); rows['previous segment, cosine of means'] = (evaluate(Ste, lambda D, i: run_adj(D, i, t)), str(t))
    t = max(grid, key=lambda t: evaluate(Str, lambda D, i: run_cos(D, i, t))[0]); rows['memory items, cosine of means'] = (evaluate(Ste, lambda D, i: run_cos(D, i, t)), str(t))
    best = max(((tt, th) for tt in TT for th in TH), key=lambda p: evaluate(Str, lambda D, i: run_token(D, i, *p))[0])
    rows['memory items, share of tokens explained'] = (evaluate(Ste, lambda D, i: run_token(D, i, *best)), str(best))
    print(name, 'true items per sequence %.1f' % np.mean([len(set(t)) for _, _, t in Ste]))
    for k, ((a, ni), thr) in rows.items(): print('   %-42s ARI %.3f items %.1f thr %s' % (k, a, ni, thr))
    out[name] = {k: dict(ari=a, items=ni, thr=thr) for k, ((a, ni), thr) in rows.items()}
# pair AUC: same action vs different action (same video, non-adjacent, pure segments); same dish vs other dish (same person)
for tt in [0.6, 0.7, 0.8, None]:
    pa, na, pd_, nd = [], [], [], []
    for P in tep:
        D = DAT[P]; N = len(D['vid'])
        for a, b in itertools.combinations(range(N), 2):
            s = 0.5 * (tok_score(D, [a], b, tt) + tok_score(D, [b], a, tt))
            if D['vid'][a] == D['vid'][b]:
                pd_.append(s)
                if abs(int(D['seg'][a]) - int(D['seg'][b])) > 1 and D['pur'][a] >= 0.7 and D['pur'][b] >= 0.7: (pa if D['act'][a] == D['act'][b] else na).append(s)
            else: nd.append(s)
    print('token cosine cut %s: AUC same vs different action %.3f (%d/%d) | same vs other dish %.3f' % (tt, auc(np.array(pa), np.array(na)), len(pa), len(na), auc(np.array(pd_), np.array(nd))))
    out[f'auc_tok_{tt}'] = dict(action=float(auc(np.array(pa), np.array(na))), dish=float(auc(np.array(pd_), np.array(nd))))
pa, na = [], []
for P in tep:
    D = DAT[P]; N = len(D['vid'])
    for a, b in itertools.combinations(range(N), 2):
        if D['vid'][a] == D['vid'][b] and abs(int(D['seg'][a]) - int(D['seg'][b])) > 1 and D['pur'][a] >= 0.7 and D['pur'][b] >= 0.7:
            (pa if D['act'][a] == D['act'][b] else na).append(float(D['mean'][a] @ D['mean'][b]))
print('cosine of means: AUC same vs different action %.3f' % auc(np.array(pa), np.array(na))); out['auc_mean_action'] = float(auc(np.array(pa), np.array(na)))
json.dump(out, open(f'results/bftok_rule_c{C}_L{L}.json', 'w'), indent=1)
