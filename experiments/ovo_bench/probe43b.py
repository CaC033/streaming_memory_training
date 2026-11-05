"""ovo-43 post-hoc (not pre-registered): does the correct option rank first among the 3 options the model did NOT choose (own clip)?
Probe = in-context option state (optctx) as in probe43, out-of-fold scores saved; conditions C (own), O (other-video), S0 (shuffled).
Also the model's own final logits and logit lens (C and O) with the same masking. Chance = 1/3."""
import sys, json, csv, numpy as np
from probe43 import *
from multiprocessing import Pool
cpred = np.array([int(np.argmax(rows[i]['lgC'])) for i in ids])
def job2(L):
    rng = np.random.default_rng(2000 + L); folds = list(GroupKFold(5).split(np.arange(n), groups=vid)); out = []
    for c in ['C', 'O', 'S0']:
        src = 'C' if c == 'S0' else c; sc = np.zeros((n, 4))
        for tr, te in folds:
            X = feats_ctx(Z['opt' + src][:, L], tr); yy = y.copy()
            if c == 'S0': yy = rng.integers(0, 4, n)
            gk = GroupKFold(3); best = None
            for lam in LAMS:
                acc = []
                for a, b in gk.split(tr, groups=vid[tr]):
                    w = fit(X[tr[a]], yy[tr[a]], lam); acc.append(((X[tr[b]] @ w).argmax(1) == yy[tr[b]]).mean())
                if best is None or np.mean(acc) > best[0]: best = (np.mean(acc), lam)
            w = fit(X[tr], yy[tr], best[1]); sc[te] = X[te] @ w
        m = sc.copy(); m[np.arange(n), cpred] = -np.inf
        out += [dict(id=ids[q], probe='optctx_runnerup', layer=L, cond=c, ok=int(m[q].argmax() == y[q]), ok_top=int(sc[q].argmax() == y[q])) for q in range(n)]
    print('L', L, flush=True); return out
if __name__ == '__main__':
    with Pool(16) as p: res = p.map(job2, list(range(NL)), chunksize=1)
    allr = [r for rr in res for r in rr]
    for c in ['C', 'O']:
        lg = np.array([rows[i]['lg' + c] for i in ids]); lens = np.array([rows[i]['lens' + c] for i in ids])
        for L in range(NL + 1):
            s = (lg if L == NL else lens[:, L]).copy(); s[np.arange(n), cpred] = -np.inf
            allr += [dict(id=ids[q], probe='final_runnerup' if L == NL else 'lens_runnerup', layer=L, cond=c, ok=int(s[q].argmax() == y[q]), ok_top=-1) for q in range(n)]
    with open(f'{OUTD}/runnerup43.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(allr[0].keys())); w.writeheader(); w.writerows(allr)
    print('ALL_DONE', len(allr), flush=True)
