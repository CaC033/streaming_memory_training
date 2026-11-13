import numpy as np

def mc_linear_fit(X, y, l2=1.0, maxiter=500):
    """X: (n, n_opt, d) per-option features; y: (n,) correct option index. Shared weight w, softmax over options."""
    from scipy.optimize import minimize
    n, k, d = X.shape
    def f(w):
        s = X @ w
        s = s - s.max(1, keepdims=True)
        p = np.exp(s); p /= p.sum(1, keepdims=True)
        ce = -np.log(p[np.arange(n), y] + 1e-12).mean() + 0.5 * l2 * (w @ w) / n
        g = np.einsum('nk,nkd->d', p, X) / n - X[np.arange(n), y].mean(0) + l2 * w / n
        return ce, g
    r = minimize(f, np.zeros(d), jac=True, method='L-BFGS-B', options={'maxiter': maxiter})
    return r.x

def mc_linear_ce(X, y, w):
    """Per-example cross-entropy (nat) of the option softmax."""
    s = X @ w
    s = s - s.max(1, keepdims=True)
    lp = s - np.log(np.exp(s).sum(1, keepdims=True))
    return -lp[np.arange(len(y)), y]

def heldout_ce(X, y, groups, folds=5, l2=1.0, seed=0, n_opt=4):
    """Grouped K-fold: per-example held-out CE. X=None gives the uniform-prior baseline log(n_opt)."""
    y = np.asarray(y); groups = np.asarray(groups)
    if X is None:
        return np.full(len(y), np.log(float(n_opt)))
    ug = np.unique(groups); rng = np.random.default_rng(seed); rng.shuffle(ug)
    fold_of = {g: i % folds for i, g in enumerate(ug)}
    fid = np.array([fold_of[g] for g in groups])
    out = np.zeros(len(y))
    for f in range(folds):
        tr, te = fid != f, fid == f
        mu = X[tr].reshape(-1, X.shape[-1]).mean(0); sd = X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
        w = mc_linear_fit((X[tr] - mu) / sd, y[tr], l2)
        out[te] = mc_linear_ce((X[te] - mu) / sd, y[te], w)
    return out

def cond_info_ci(ce_base, ce_full, groups, B=2000, seed=0):
    """Conditional usable information = mean(ce_base - ce_full), with cluster bootstrap 95% CI (nat)."""
    d = np.asarray(ce_base) - np.asarray(ce_full); groups = np.asarray(groups)
    ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        pick = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        bs.append(d[pick].mean())
    return float(d.mean()), np.percentile(bs, [2.5, 97.5])

def online_codelength(X, y, groups, fractions=None, l2=1.0, seed=0, n_opt=4):
    """Prequential (online) code in nats: train on the first blocks of clusters, encode the next block."""
    if fractions is None:
        fractions = [0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
    y = np.asarray(y); groups = np.asarray(groups)
    ug = np.unique(groups); rng = np.random.default_rng(seed); rng.shuffle(ug)
    order = np.concatenate([np.where(groups == g)[0] for g in ug])
    cuts = [max(1, int(f * len(order))) for f in fractions]
    total = cuts[0] * np.log(n_opt); rows = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        tr, te = order[:a], order[a:b]
        mu = X[tr].reshape(-1, X.shape[-1]).mean(0); sd = X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
        w = mc_linear_fit((X[tr] - mu) / sd, y[tr], l2)
        ce = mc_linear_ce((X[te] - mu) / sd, y[te], w).sum()
        total += ce; rows.append((a, b - a, ce / (b - a)))
    return float(total), rows

def learning_curve(X, y, groups, test_frac=0.3, sizes=None, l2=1.0, seed=0):
    """Held-out mean CE vs number of training examples (clusters split once)."""
    if sizes is None:
        sizes = [100, 300, 1000, 3000]
    y = np.asarray(y); groups = np.asarray(groups)
    ug = np.unique(groups); rng = np.random.default_rng(seed); rng.shuffle(ug)
    nt = int(len(ug) * test_frac); te = np.isin(groups, ug[:nt]); trpool = np.where(~te)[0]
    rng.shuffle(trpool); out = []
    for s in sizes:
        if s > len(trpool):
            break
        tr = trpool[:s]
        mu = X[tr].reshape(-1, X.shape[-1]).mean(0); sd = X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
        w = mc_linear_fit((X[tr] - mu) / sd, y[tr], l2)
        out.append((s, float(mc_linear_ce((X[te] - mu) / sd, y[te], w).mean())))
    return out

def shuffle_labels(y, n_opt=4, seed=0):
    """Control task: random option per example (probe can only memorise)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_opt, size=len(y))
