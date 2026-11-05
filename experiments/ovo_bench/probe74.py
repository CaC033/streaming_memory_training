"""ovo-74 usable-information probe (diagnostic only, NOT method training).
Y = correct option. X = optC (own evidence clip, option-token mean in answer suffix), controls optO (other-video clip,
same blocks/timestamps), optE (option text alone through the LM), shuffled labels (3 seeds), uniform / position prior.
Families: linear multiple-choice probe (kernel mc_linear_*; L2 chosen by inner 3-fold grouped CV, same grid for all
conditions) and a small nonlinear probe (shared 2-layer MLP per option vector, softmax over options; fixed settings).
Outer: 5-fold grouped by video. Regimes: pooled (380), D2-only (190), right-only (190).
Usage: probe74.py prep | smoke | main | an"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'
import sys, json, glob, time, csv, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
R43 = f'{B}/results/r43'; OD = f'{B}/analysis74'; os.makedirs(OD, exist_ok=True)
LAYERS = [12, 16, 20, 24, 28]; CONDS = ['C', 'O', 'E', 'S0', 'S1', 'S2']; GRID = [1e1, 1e2, 1e3, 1e4, 1e5]
NF = 5; NOPT = 4

# ---- kernel functions (copied from usable-information-probe/kernel.py) ----
def mc_linear_fit(X, y, l2=1.0, maxiter=500):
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
    s = X @ w
    s = s - s.max(1, keepdims=True)
    lp = s - np.log(np.exp(s).sum(1, keepdims=True))
    return -lp[np.arange(len(y)), y]
def shuffle_labels(y, n_opt=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_opt, size=len(y))
# ---------------------------------------------------------------------------
def softmax(s):
    s = s - s.max(1, keepdims=True); p = np.exp(s); return p / p.sum(1, keepdims=True)
def fold_ids(groups, k, seed):
    ug = np.unique(groups); rng = np.random.default_rng(seed); rng.shuffle(ug)
    fo = {g: i % k for i, g in enumerate(ug)}; return np.array([fo[g] for g in groups])
def stdz(Xtr, *Xs):
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0); sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    return [((x - mu) / sd).astype(np.float32) for x in (Xtr,) + Xs]
def lin_fit_sel(Xtr, ytr, gtr):
    fid = fold_ids(gtr, 3, 1); ce = []
    for l2 in GRID:
        c = []
        for f in range(3):
            a, b = fid != f, fid == f
            w = mc_linear_fit(Xtr[a], ytr[a], l2); c.append(mc_linear_ce(Xtr[b], ytr[b], w).sum())
        ce.append(sum(c) / len(ytr))
    l2 = GRID[int(np.argmin(ce))]; return mc_linear_fit(Xtr, ytr, l2), l2
def mlp_fit_predict(Xtr, ytr, gtr, Xte, seeds=(0, 1, 2), hid=64, drop=0.2, lr=1e-3, wd=0.01, bs=32, maxep=100, pat=10, overfit=False):
    import torch, torch.nn as nn
    torch.set_num_threads(1)
    d = Xtr.shape[-1]; P = []; info = []
    for sd_ in seeds:
        torch.manual_seed(sd_); rng = np.random.default_rng(sd_)
        net = nn.Sequential(nn.Linear(d, hid), nn.GELU(), nn.Dropout(0.0 if overfit else drop), nn.Linear(hid, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        if overfit: tr_i, va_i = np.arange(len(ytr)), np.arange(len(ytr))
        else:
            ug = np.unique(gtr); rng.shuffle(ug); vg = ug[:max(1, int(round(0.2 * len(ug))))]
            va_i = np.where(np.isin(gtr, vg))[0]; tr_i = np.where(~np.isin(gtr, vg))[0]
        Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr.astype(np.int64)); lossf = nn.CrossEntropyLoss()
        best, bst, bad, ep_best = 1e9, None, 0, 0
        for ep in range(maxep):
            net.train(); perm = rng.permutation(tr_i)
            for s in range(0, len(perm), bs):
                j = torch.from_numpy(perm[s:s + bs]); opt.zero_grad()
                loss = lossf(net(Xt[j]).squeeze(-1), yt[j]); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad(): v = float(lossf(net(Xt[va_i]).squeeze(-1), yt[va_i]))
            if v < best - 1e-4: best, bst, bad, ep_best = v, {k: t.clone() for k, t in net.state_dict().items()}, 0, ep
            else:
                bad += 1
                if bad >= pat and not overfit: break
        net.load_state_dict(bst); net.eval()
        with torch.no_grad(): P.append(softmax(net(torch.from_numpy(Xte)).squeeze(-1).numpy().astype(np.float64)))
        info.append((ep_best, best))
    return np.mean(P, 0), info
def load_meta():
    rows = {}
    for f in sorted(glob.glob(f'{R43}/p*.jsonl')):
        for l in open(f):
            x = json.loads(l); rows.setdefault(x['id'], x)
    ids = sorted(rows); return ids, rows
def prep():
    ids, rows = load_meta(); F = {c: [] for c in ['C', 'O', 'E']}
    for i in ids:
        z = np.load(f'{R43}/npz/{i}.npz')
        for c in F: F[c].append(z['opt' + c][LAYERS].astype(np.float16))
    np.savez(f'{OD}/feat74.npz', ids=np.array(ids), **{c: np.stack(v) for c, v in F.items()})
    print('prep done', {c: np.stack(v).shape for c, v in F.items()}, flush=True)
D = {}
def init():
    ids, rows = load_meta(); z = np.load(f'{OD}/feat74.npz'); assert list(z['ids']) == ids
    D['ids'] = ids; D['vid'] = np.array([rows[i]['video'] for i in ids]); D['y'] = np.array([rows[i]['gt'] for i in ids])
    D['grp'] = np.array([rows[i]['grp'] for i in ids]); D['chC'] = np.array([int(np.argmax(rows[i]['lgC'])) for i in ids])
    D['lgC'] = np.array([rows[i]['lgC'] for i in ids]); D['lgO'] = np.array([rows[i]['lgO'] for i in ids])
    for c in ['C', 'O', 'E']: D[c] = z[c]
REG = {'pooled': lambda: np.ones(len(D['y']), bool), 'D2only': lambda: D['grp'] == 'D2', 'rightonly': lambda: D['grp'] == 'right'}
def run_task(t):
    """t = (regime, L, cond, fam, ntrain, rep) -> oof probs over regime rows (and labels used)."""
    reg, L, cond, fam, ntr, rep = t; t0 = time.time()
    m = REG[reg](); li = LAYERS.index(L); src = cond[0] if cond[0] in 'COE' else 'C'
    X = D[src][m][:, li].astype(np.float32); g = D['vid'][m]; y = D['y'][m].copy()
    if cond.startswith('S'): y = shuffle_labels(y, 4, int(cond[1]))
    fid = fold_ids(g, NF, 0); P = np.zeros((len(y), 4)); l2s = []
    for f in range(NF):
        tr, te = np.where(fid != f)[0], np.where(fid == f)[0]
        if ntr is not None:
            tr = np.random.default_rng(100 * rep + f).permutation(tr)[:ntr]
        Xtr, Xte = stdz(X[tr], X[te])
        if fam == 'lin':
            w, l2 = lin_fit_sel(Xtr.astype(np.float64), y[tr], g[tr]); l2s.append(l2); P[te] = softmax(Xte.astype(np.float64) @ w)
        else:
            P[te], _ = mlp_fit_predict(Xtr, y[tr], g[tr], Xte)
    return t, P, y, l2s, time.time() - t0
def tasks_main():
    T = []
    for reg in ['pooled', 'D2only', 'rightonly']:
        for L in LAYERS:
            for cond in CONDS:
                for fam in ['lin', 'mlp']: T.append((reg, L, cond, fam, None, 0))
    for reg, sizes in [('pooled', [100, 200]), ('D2only', [50, 100])]:
        for L in LAYERS:
            for cond in ['C', 'O']:
                for fam in ['lin', 'mlp']:
                    for s in sizes:
                        for rep in range(3): T.append((reg, L, cond, fam, s, rep))
    return T
def smoke():
    init(); y = D['y']; li = LAYERS.index(20)
    for n in [50, 100]:
        idx = np.random.default_rng(0).permutation(len(y))[:n]
        X, = stdz(D['C'][idx, li].astype(np.float32))
        w = mc_linear_fit(X.astype(np.float64), y[idx], 1e-3, maxiter=2000); ce = mc_linear_ce(X.astype(np.float64), y[idx], w).mean()
        P, info = mlp_fit_predict(X, y[idx], D['vid'][idx], X, seeds=(0,), maxep=300, overfit=True)
        cem = -np.log(P[np.arange(n), y[idx]] + 1e-12).mean()
        print(f'OVERFIT n={n} layer20 optC: linear train CE {ce:.4f} | MLP train CE {cem:.4f} (best epoch {info[0][0]})', flush=True)
    for t in [('pooled', 20, 'C', 'lin', None, 0), ('pooled', 20, 'C', 'mlp', None, 0)]:
        t, P, yy, l2s, dt = run_task(t); ce = -np.log(P[np.arange(len(yy)), yy]).mean()
        print('TIMING', t, f'{dt:.1f}s heldout CE {ce:.4f} acc {(P.argmax(1) == yy).mean():.3f} l2 {l2s}', flush=True)
def main():
    from multiprocessing import Pool
    init(); T = tasks_main(); T.sort(key=lambda t: (t[3] != 'lin', t[4] is not None)); out = {}
    nproc = int(os.environ.get('NPROC', '32')); t0 = time.time()
    with Pool(nproc) as pool:
        for k, (t, P, y, l2s, dt) in enumerate(pool.imap_unordered(run_task, T)):
            out['|'.join(map(str, t))] = dict(P=P.tolist(), y=y.tolist(), l2=l2s)
            if k % 20 == 0: print(f'{k}/{len(T)} {time.time() - t0:.0f}s last {t} {dt:.0f}s', flush=True)
    json.dump(out, open(f'{OD}/oof74.json', 'w')); print('MAIN_DONE', len(out), f'{time.time() - t0:.0f}s', flush=True)
if __name__ == '__main__':
    {'prep': prep, 'smoke': smoke, 'main': main}[sys.argv[1]]()

