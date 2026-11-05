import json, random, itertools, sys, numpy as np, torch, torch.nn.functional as F
from collections import Counter, defaultdict
DEV = 'cuda'; torch.manual_seed(0)
FE = torch.load('results/bf_err2/feats.pt', weights_only=False)
TRP = {'P03', 'P04', 'P05', 'P06', 'P07', 'P08'}; GRP = 80; LAM = 1.0
def comb2(n): return n * (n - 1) / 2
def ari(a, b):
    ct = Counter(zip(a, b)); A = Counter(a); B = Counter(b); n = len(a)
    s = sum(comb2(v) for v in ct.values()); sa = sum(comb2(v) for v in A.values()); sb = sum(comb2(v) for v in B.values())
    e = sa * sb / comb2(n); mx = (sa + sb) / 2
    return (s - e) / (mx - e) if mx != e else 1.0
def auc(pos, neg):
    x = np.concatenate([pos, neg]); r = x.argsort().argsort() + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
g = torch.Generator(device=DEV).manual_seed(1); RX = torch.randn(256, 1024, device=DEV, generator=g) / 16
def sparse(K, k=32):
    z = F.relu(K @ RX); t = z.topk(k, -1); out = torch.zeros_like(z).scatter_(-1, t.indices, t.values); return F.normalize(out, dim=-1)
def feats(K, V, kind):
    if kind == 'dense': return K, V
    if kind == 'sparse keys': return sparse(K), V
    if kind == 'next frame, dense': return K[:-GRP], V[GRP:]
    if kind == 'next frame, sparse keys': return sparse(K)[:-GRP], V[GRP:]
res = {}
for C, L in [(16, 0), (16, 16), (8, 0)]:
    Dd = FE[C]; vid = np.array(Dd['vid']); seg = np.array(Dd['seg']); part = np.array([v.split('_')[0] for v in vid])
    act = np.array([max(c, key=c.get) if c else 'none' for c in Dd['cov']]); pur = np.array([max(c.values()) / sum(c.values()) if c else 0 for c in Dd['cov']])
    Kall = [k.to(DEV).float() for k in Dd['K'][L]]; Vall = [v.to(DEV).float() for v in Dd['V'][L]]
    rr = random.Random(1)
    def streams(parts, n, seed):
        rr = random.Random(seed); byv = defaultdict(list)
        for i in range(len(vid)):
            if part[i] in parts: byv[vid[i]].append(i)
        for v in byv: byv[v].sort(key=lambda i: seg[i])
        byp = defaultdict(list); [byp[v.split('_')[0]].append(v) for v, l in byv.items() if len(l) >= 2]
        ps = [p for p, l in byp.items() if len(l) >= 4]; out = []
        for _ in range(n):
            pick = rr.sample(byp[rr.choice(ps)], 4); visits = []
            for v in pick:
                l = byv[v]; h = (len(l) + 1) // 2; visits += [(v, 0, l[:h]), (v, 1, l[h:])]
            while True:
                rr.shuffle(visits); pos = {(v, k): j for j, (v, k, _) in enumerate(visits)}
                if all(pos[(v, 0)] + 1 < pos[(v, 1)] for v in pick): break
            idx = [i for _, _, l in visits for i in l]; out.append((idx, [vid[i] for i in idx]))
        return out
    def videos(parts):
        byv = defaultdict(list)
        for i in range(len(vid)):
            if part[i] in parts: byv[vid[i]].append(i)
        return [(sorted(l, key=lambda i: seg[i]), [act[i] for i in sorted(l, key=lambda i: seg[i])]) for l in byv.values() if len(l) >= 3]
    trp = set(part) & TRP; tep = set(part) - TRP
    S_tr, S_te = streams(trp, 60, 1), streams(tep, 150, 2); V_tr, V_te = videos(trp), videos(tep)
    def ev(seqs, fn): return float(np.mean([ari(t, fn(i)) for i, t in seqs])), float(np.mean([len(set(fn(i))) for i, t in seqs]))
    out = {}
    def run_cos(idx, th):
        mk = [F.normalize(k.mean(0), dim=0) for k in Kall]; keys, lab = [], []
        for b in idx:
            x = mk[b]
            if keys:
                s = torch.stack([F.normalize(k, dim=0) @ x for k in keys]); j = int(s.argmax())
                if float(s[j]) >= th: keys[j] = keys[j] + x; lab.append(j); continue
            keys.append(x.clone()); lab.append(len(keys) - 1)
        return lab
    for name, Str, Ste in [('interleaved dishes', S_tr, S_te), ('actions within one video', V_tr, V_te)]:
        t = max(np.arange(0.3, 0.99, 0.05), key=lambda t: ev(Str, lambda i: run_cos(i, t))[0])
        out.setdefault(name, {})['cosine of means'] = ev(Ste, lambda i: run_cos(i, t)) + (float(t),)
    for kind in ['dense', 'sparse keys', 'next frame, dense', 'next frame, sparse keys']:
        FK, FV = zip(*[feats(k, v, kind) for k, v in zip(Kall, Vall)]); D = FK[0].shape[1]; I = torch.eye(D, device=DEV)
        GG = [k.T @ k for k in FK]; CC = [v.T @ k for k, v in zip(FK, FV)]; VN = [float((v ** 2).sum()) for v in FV]
        Wseg = [torch.linalg.solve(GG[i] + LAM * I, CC[i].T).T for i in range(len(FK))]
        def err(W, b): return float(((FV[b] - FK[b] @ W.T) ** 2).sum()) / VN[b]
        def run(idx, logsig, logalpha):
            items, lab = [], []
            for b in idx:
                if items:
                    e = torch.tensor([err(it['W'], b) for it in items]); cnt = torch.tensor([float(it['n']) for it in items])
                    lg = torch.cat([torch.log(cnt) - e / np.exp(logsig), torch.tensor([logalpha - 1.0 / np.exp(logsig)])]); j = int(lg.argmax())
                else: j = 0
                if items and j < len(items):
                    it = items[j]; it['G'] = it['G'] + GG[b]; it['C'] = it['C'] + CC[b]; it['n'] += 1; it['W'] = torch.linalg.solve(it['G'] + LAM * I, it['C'].T).T; lab.append(j)
                else: items.append(dict(G=GG[b].clone(), C=CC[b].clone(), n=1, W=Wseg[b])); lab.append(len(items) - 1)
            return lab
        grid = [(ls, la) for ls in np.log([0.01, 0.03, 0.1, 0.3]) for la in np.log([0.03, 0.3, 1, 3, 30])]
        for name, Str, Ste in [('interleaved dishes', S_tr, S_te), ('actions within one video', V_tr, V_te)]:
            bp = max(grid, key=lambda p: ev(Str, lambda i: run(i, *p))[0]); out[name]['reconstruction, ' + kind] = ev(Ste, lambda i: run(i, *bp)) + (str(np.round(np.exp(bp), 3)),)
        ti = [i for i in range(len(vid)) if part[i] in tep]; pa, na, pdd, nd, es = [], [], [], [], []
        for a, b in itertools.combinations(ti, 2):
            if part[a] != part[b]: continue
            s = -0.5 * (err(Wseg[a], b) + err(Wseg[b], a)); es.append(-s)
            if vid[a] == vid[b]:
                pdd.append(s)
                if abs(int(seg[a]) - int(seg[b])) > 1 and pur[a] >= 0.7 and pur[b] >= 0.7: (pa if act[a] == act[b] else na).append(s)
            else: nd.append(s)
        out['pair AUC ' + kind] = dict(dish=float(auc(np.array(pdd), np.array(nd))), action=float(auc(np.array(pa), np.array(na))), err_same_dish=float(-np.mean(pdd)), err_other_dish=float(-np.mean(nd)))
        print(C, L, kind, 'pair AUC dish %.3f action %.3f | mean cross error same dish %.3f other dish %.3f' % (out['pair AUC ' + kind]['dish'], out['pair AUC ' + kind]['action'], -np.mean(pdd), -np.mean(nd)), flush=True)
    for name in ['interleaved dishes', 'actions within one video']:
        print(C, L, name)
        for k, (a, ni, th) in out[name].items(): print('   %-42s ARI %.3f items %.1f  setting %s' % (k, a, ni, th), flush=True)
    res[f'c{C}_L{L}'] = out
json.dump(res, open('results/bf_err2/offline_rules.json', 'w'), indent=1); print('ALL_DONE')
