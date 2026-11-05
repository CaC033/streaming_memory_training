"""ovo-43 probes (CPU). Out-of-fold (GroupKFold by video, 5 folds, all 380 questions pooled) correctness of linear probes that pick
the correct option, per layer, per feature source and condition. Writes analysis43/oof_<probe>.csv (one row per question x layer x cond).
Probes (conditional logit = softmax over the 4 options with shared weights, L2 penalty chosen by inner 3-fold group CV):
  ans    h = answer-position residual (layer L), o_k = context-free option embedding (layer L):  phi_k = [vec(Ph (x) Qo_k), Qo_k]
  vis    h = mean over evidence visual tokens (row r: 0 = input embedding, r = output of block r-1), o_k = option embedding layer max(r-1,0)
  optctx z_k = option-token mean inside the answer suffix (layer L) minus its mean over the 4 options:  phi_k = P z_k
Conditions: C own clip, O other-video clip (same question), S own clip with training labels replaced by random options (3 draws),
Q question only (ans only). Also cosine(h, o_k) zero-training baseline for ans / vis."""
import os, sys, json, glob, numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from multiprocessing import Pool
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r43'; OUTD = f'{B}/analysis43'; os.makedirs(OUTD, exist_ok=True)
rows = {}
for f in sorted(glob.glob(f'{R}/p*.jsonl')):
    for l in open(f):
        x = json.loads(l); rows.setdefault(x['id'], x)
ids = sorted(rows); n = len(ids); vid = np.array([rows[i]['video'] for i in ids]); y = np.array([rows[i]['gt'] for i in ids])
print('questions', n, 'videos', len(set(vid)), flush=True)
Z = {k: [] for k in ['resC', 'resO', 'resQ', 'visC', 'visO', 'optC', 'optO', 'optE']}
for i in ids:
    d = np.load(f'{R}/npz/{i}.npz')
    for k in Z: Z[k].append(d[k])
Z = {k: np.stack(v).astype(np.float32) for k, v in Z.items()}   # res (n,NL,d) vis (n,NL+1,d) opt (n,NL,4,d)
NL = Z['resC'].shape[1]; P1 = 24; P2 = 64; LAMS = [1e-3, 1e-2, 1e-1]
def pca_fit(X, p):
    mu = X.mean(0); U, s, Vt = np.linalg.svd(X - mu, full_matrices=False); return mu, Vt[:p]
def feats_bil(h, o, tr):
    """h (n,d), o (n,4,d) -> (n,4,f) using PCA fitted on training rows tr."""
    mh, Ph = pca_fit(h[tr], P1); mo, Po = pca_fit(o[tr].reshape(-1, o.shape[-1]), P1)
    a = (h - mh) @ Ph.T; b = (o - mo) @ Po.T
    a /= a[tr].std(0) + 1e-6; b /= b[tr].reshape(-1, P1).std(0) + 1e-6
    return np.concatenate([(a[:, None, :, None] * b[:, :, None, :]).reshape(len(h), 4, -1), b], -1)
def feats_ctx(o, tr):
    z = o - o.mean(1, keepdims=True); m, P = pca_fit(z[tr].reshape(-1, z.shape[-1]), P2); f = (z - m) @ P.T
    return f / (f[tr].reshape(-1, P2).std(0) + 1e-6)
def fit(X, yy, lam):
    n_, k, f = X.shape
    def obj(w):
        s = X @ w; s -= s.max(1, keepdims=True); p = np.exp(s); p /= p.sum(1, keepdims=True)
        L = -np.log(p[np.arange(n_), yy] + 1e-12).mean() + 0.5 * lam * w @ w
        g = p.copy(); g[np.arange(n_), yy] -= 1; G = np.einsum('nk,nkf->f', g, X) / n_ + lam * w
        return L, G
    return minimize(obj, np.zeros(f), jac=True, method='L-BFGS-B', options=dict(maxiter=300)).x
def cv_pred(X, yy, groups, tr, te, rng):
    """fit on tr (lambda by inner group CV), predict te."""
    gk = GroupKFold(3); best = None
    for lam in LAMS:
        acc = []
        for a, b in gk.split(tr, groups=groups[tr]):
            w = fit(X[tr[a]], yy[tr[a]], lam); acc.append(((X[tr[b]] @ w).argmax(1) == yy[tr[b]]).mean())
        if best is None or np.mean(acc) > best[0]: best = (np.mean(acc), lam)
    w = fit(X[tr], yy[tr], best[1]); return (X[te] @ w).argmax(1), best[1]
def job(args):
    probe, L = args; out = []; rng = np.random.default_rng(1000 + L); folds = list(GroupKFold(5).split(np.arange(n), groups=vid))
    conds = {'ans': ['C', 'O', 'Q'], 'vis': ['C', 'O'], 'optctx': ['C', 'O']}[probe]
    for c in conds + ['S0', 'S1', 'S2']:
        src = 'C' if c.startswith('S') else c; pred = np.full(n, -1); lamv = []
        for tr, te in folds:
            if probe == 'ans': X = feats_bil(Z['res' + src][:, L], Z['optE'][:, L], tr)
            elif probe == 'vis': X = feats_bil(Z['vis' + src][:, L], Z['optE'][:, max(L - 1, 0)], tr)
            else: X = feats_ctx(Z['opt' + src][:, L], tr)
            yy = y.copy()
            if c.startswith('S'): yy = rng.integers(0, 4, n)
            p, lam = cv_pred(X, yy, vid, tr, te, rng); pred[te] = p; lamv.append(lam)
        out += [dict(id=ids[q], probe=probe, layer=L, cond=c, pred=int(pred[q]), ok=int(pred[q] == y[q])) for q in range(n)]
    if probe in ('ans', 'vis'):
        for src in (['C', 'O', 'Q'] if probe == 'ans' else ['C', 'O']):
            h = Z[('res' if probe == 'ans' else 'vis') + src][:, L]; o = Z['optE'][:, L if probe == 'ans' else max(L - 1, 0)]
            cs = np.einsum('nd,nkd->nk', h / np.linalg.norm(h, axis=-1, keepdims=True), o / np.linalg.norm(o, axis=-1, keepdims=True))
            out += [dict(id=ids[q], probe=probe + '_cos', layer=L, cond=src, pred=int(cs[q].argmax()), ok=int(cs[q].argmax() == y[q])) for q in range(n)]
    print(probe, L, 'done', flush=True); return out
if __name__ == '__main__':
    tasks = [('ans', L) for L in range(NL)] + [('vis', L) for L in range(NL + 1)] + [('optctx', L) for L in range(NL)]
    if len(sys.argv) > 1 and sys.argv[1] == 'smoke': tasks = [('ans', 20), ('vis', 0), ('optctx', 20)]
    with Pool(int(os.environ.get('NPROC', '16'))) as pool: res = pool.map(job, tasks, chunksize=1)
    import csv
    allr = [r for rr in res for r in rr]
    with open(f'{OUTD}/oof43{"_smoke" if len(sys.argv) > 1 else ""}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(allr[0].keys())); w.writeheader(); w.writerows(allr)
    print('ALL_DONE rows', len(allr), flush=True)
