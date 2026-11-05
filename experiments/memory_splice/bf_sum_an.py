"""Analysis for bf_sum.py. Test persons P09-P15; thresholds tuned on P03-P08. Features centred by the training-person mean, then L2-normalised."""
import json, glob, random, itertools, numpy as np, csv
from collections import Counter, defaultdict
TRP = {'P03', 'P04', 'P05', 'P06', 'P07', 'P08'}; BG = {'SIL', 'none'}
def comb2(n): return n * (n - 1) / 2
def ari(a, b):
    ct = Counter(zip(a, b)); A = Counter(a); B = Counter(b); n = len(a)
    s = sum(comb2(v) for v in ct.values()); sa = sum(comb2(v) for v in A.values()); sb = sum(comb2(v) for v in B.values())
    e = sa * sb / comb2(n); mx = (sa + sb) / 2
    return (s - e) / (mx - e) if mx != e else 1.0
def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0: return float('nan')
    x = np.concatenate([pos, neg]); r = x.argsort(kind='stable').argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
def run_cos(X, idx, th):          # compare new chunk with every existing segment (running sum of normalised vectors); merge if best >= th
    keys, lab = [], []
    for b in idx:
        x = X[b]
        if keys:
            K = np.stack(keys); s = (K / np.linalg.norm(K, axis=1, keepdims=True)) @ x; j = int(s.argmax())
            if s[j] >= th: keys[j] = keys[j] + x; lab.append(j); continue
        keys.append(x.copy()); lab.append(len(keys) - 1)
    return lab
rows = []
for f in sorted(glob.glob('results/bf_sum/feats_c*.npz'), key=lambda f: -int(f.split('_c')[1].split('.')[0])):
    C = int(f.split('_c')[1].split('.')[0]); Z = np.load(f); vid = Z['vid']; seg = Z['seg']; cov = [json.loads(x) for x in Z['cov']]
    part = np.array([v.split('_')[0] for v in vid]); dish = np.array([v.split('_', 1)[1] for v in vid])
    act = np.array([max(c, key=c.get) if c else 'none' for c in cov]); pur = np.array([max(c.values()) / sum(c.values()) if c else 0 for c in cov])
    tr = np.isin(part, list(TRP)); te = ~tr; ti = np.where(te)[0]
    fg = (pur >= 0.7) & ~np.isin(act, list(BG))
    byv = defaultdict(list)
    for i in range(len(vid)): byv[vid[i]].append(i)
    for v in byv: byv[v].sort(key=lambda i: seg[i])
    vids_tr = [v for v in byv if v.split('_')[0] in TRP and len(byv[v]) >= 3]; vids_te = [v for v in byv if v.split('_')[0] not in TRP and len(byv[v]) >= 3]
    # interleaved-dish streams (as in earlier checks): 4 videos of one person, each split in two halves, halves shuffled
    def streams(persons, n, seed):
        rr = random.Random(seed); byp = defaultdict(list)
        for v, l in byv.items():
            if v.split('_')[0] in persons and len(l) >= 2: byp[v.split('_')[0]].append(v)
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
    S_tr = streams(TRP, 60, 1); S_te = streams(set(part) - TRP, 150, 2)
    feats = sorted(k for k in Z.files if '_L' in k)
    print(f'===== chunk {C} s: chunks {len(vid)}, test chunks {te.sum()}, test chunks with one clear action {int((fg & te).sum())}', flush=True)
    for k in feats:
        X = Z[k].astype(np.float32); X = X - X[tr].mean(0); X = X / np.linalg.norm(X, axis=1, keepdims=True); S = X @ X.T
        r = dict(chunk=C, feature=k.rsplit('_L', 1)[0].replace('_', ' '), layer=int(k.rsplit('_L', 1)[1]))
        I = ti[:, None]; J = ti[None, :]; up = np.triu(np.ones((len(ti), len(ti)), bool), 1)
        sp = part[I] == part[J]; sv = vid[I] == vid[J]; far = np.abs(seg[I] - seg[J]) > 1; ff = fg[I] & fg[J]; sa = act[I] == act[J]; sd = dish[I] == dish[J]
        Ss = S[np.ix_(ti, ti)]
        m = up & sv & far & ff; r['same action vs different, same video'] = auc(Ss[m & sa], Ss[m & ~sa])
        m = up & ~sp & ff; r['same action vs different, different kitchens'] = auc(Ss[m & sa], Ss[m & ~sa])
        m = up & sp & ~sv; r['same dish vs different, same kitchen'] = auc(Ss[up & sp & sv], Ss[m])
        m = up & ~sp; r['same dish vs different, different kitchens'] = auc(Ss[m & sd], Ss[m & ~sd])
        bp, bn = [], []     # boundary: dissimilarity of consecutive chunks when the dominant action changes vs stays
        for v in vids_te:
            l = byv[v]
            for a, b in zip(l[:-1], l[1:]):
                if act[a] in BG or act[b] in BG: continue
                (bp if act[a] != act[b] else bn).append(1 - S[a, b])
        r['action change between consecutive chunks'] = auc(np.array(bp), np.array(bn))
        def ev_v(vs, th): return float(np.mean([ari([act[i] for i in byv[v]], run_cos(X, byv[v], th)) for v in vs]))
        def ev_s(ss, th): return float(np.mean([ari(t, run_cos(X, i, th)) for i, t in ss]))
        grid = np.arange(-0.2, 0.99, 0.05)
        th = max(grid, key=lambda t: ev_v(vids_tr, t)); r['online actions ARI'] = ev_v(vids_te, th)
        r['online actions segments per video'] = float(np.mean([len(set(run_cos(X, byv[v], th))) for v in vids_te])); r['true actions per video'] = float(np.mean([len(set(act[i] for i in byv[v])) for v in vids_te]))
        th2 = max(grid, key=lambda t: ev_s(S_tr, t)); r['online interleaved dishes ARI'] = ev_s(S_te, th2)
        rows.append(r)
        print(f"  {r['feature']:26s} L{r['layer']:<2d} action AUC same video {r['same action vs different, same video']:.3f} | across kitchens {r['same action vs different, different kitchens']:.3f} | "
              f"dish same kitchen {r['same dish vs different, same kitchen']:.3f} across {r['same dish vs different, different kitchens']:.3f} | change {r['action change between consecutive chunks']:.3f} | "
              f"online actions ARI {r['online actions ARI']:.3f} ({r['online actions segments per video']:.1f} vs {r['true actions per video']:.1f}) | dishes ARI {r['online interleaved dishes ARI']:.3f}", flush=True)
with open('results/bf_sum_summary.csv', 'w') as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('ALL_DONE')
