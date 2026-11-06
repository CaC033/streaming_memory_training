"""ovo-79 summary: right counts per budget (fine only / + all own-segment tokens / + all control-segment tokens), paired differences
(video bootstrap), linear probe beyond the fine answer scores (grouped 5-fold by video; inner-CV L2), groups and evidence length.
Usage: p79.py R79DIR R78FEATDIR"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(k, '1')
import sys, json, glob, csv, numpy as np
from scipy.optimize import minimize
RD, FD = sys.argv[1], sys.argv[2]; HL = [11, 15, 19, 23, 27]; GRID = [1e1, 1e2, 1e3, 1e4, 1e5]; NF = int(os.environ.get('NF', '5'))
def lsm(a): a = a - a.max(1, keepdims=True); return a - np.log(np.exp(a).sum(1, keepdims=True))
def fold_ids(groups, k, seed):
    ug = np.unique(groups); rng = np.random.default_rng(seed); rng.shuffle(ug); fo = {g: i % k for i, g in enumerate(ug)}
    return np.array([fo[g] for g in groups])
def softmax(s): s = s - s.max(1, keepdims=True); p = np.exp(s); return p / p.sum(1, keepdims=True)
def fit(U, H, y, l2, maxiter=500):
    X = U if H is None else np.concatenate([U, H], -1); nu = U.shape[-1]; n = len(y)
    pen = np.ones(X.shape[-1]); pen[:nu] = 1e-6
    def f(w):
        s = X @ w; s = s - s.max(1, keepdims=True); p = np.exp(s); p /= p.sum(1, keepdims=True)
        ce = -np.log(p[np.arange(n), y] + 1e-12).mean() + 0.5 * l2 * (pen * w * w).sum() / n
        g = np.einsum('nk,nkd->d', p, X) / n - X[np.arange(n), y].mean(0) + l2 * pen * w / n
        return ce, g
    return minimize(f, np.zeros(X.shape[-1]), jac=True, method='L-BFGS-B', options={'maxiter': maxiter}).x
def pred(U, H, w): X = U if H is None else np.concatenate([U, H], -1); return softmax(X @ w)
def proj(H, tr, te):
    Z = H[tr].reshape(-1, H.shape[-1]); mu = Z.mean(0); sd = Z.std(0) + 1e-6; Z = (Z - mu) / sd
    _, s, Vt = np.linalg.svd(Z, full_matrices=False); Vt = Vt[s > 1e-6 * s[0]]
    f = lambda A: (((A - mu) / sd) @ Vt.T).astype(np.float64)
    return f(H[tr]), f(H[te])
def lin_fold(U, H, y, g, tr, te):
    if H is None: w = fit(U[tr], None, y[tr], 1.0); return pred(U[te], None, w), None
    Htr, Hte = proj(H, tr, te); fid = fold_ids(g[tr], 3, 1); ce = []
    for l2 in GRID:
        c = 0.0
        for f in range(3):
            a, b = fid != f, fid == f; w = fit(U[tr][a], Htr[a], y[tr][a], l2); p = pred(U[tr][b], Htr[b], w); c += -np.log(p[np.arange(b.sum()), y[tr][b]] + 1e-12).sum()
        ce.append(c)
    l2 = GRID[int(np.argmin(ce))]; w = fit(U[tr], Htr, y[tr], l2); return pred(U[te], Hte, w), l2
def boot(d, g, B=2000, seed=0):
    ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}; rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        pick = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]); bs.append(d[pick].mean())
    return float(d.mean()), np.percentile(bs, [2.5, 97.5])
def bsum(d, g, B=2000, seed=0):
    ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}; rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        pick = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]); bs.append(d[pick].sum())
    return int(d.sum()), np.percentile(bs, [2.5, 97.5])

rows = [r for f in sorted(glob.glob(f'{RD}/v/*.jsonl')) for r in map(json.loads, open(f)) if r['kind'] == 'q']
vrows = [r for f in sorted(glob.glob(f'{RD}/v/*.jsonl')) for r in map(json.loads, open(f)) if r['kind'] == 'video']
ids = np.array([r['id'] for r in rows]); g = np.array([r['video'] for r in rows]); y = np.array([r['gt'] for r in rows]); n = len(ids)
if os.environ.get('GROUPQ'): g = ids.astype(str)
LG = {k: np.array([r['lg'][k] for r in rows], np.float64) for k in rows[0]['lg']}
OPT = {}
for f in sorted(glob.glob(f'{RD}/v/*_opt.npz')):
    z = np.load(f); A = z['opt']; cs = list(z['conds'])
    for a, i in enumerate(z['ids']):
        for b, c in enumerate(cs): OPT.setdefault(c, {})[int(i)] = A[a, b].copy()
    del A
OPT = {c: np.stack([d[int(i)] for i in ids]) for c, d in OPT.items()}
NL = {}
for f in sorted(glob.glob(f'{FD}/*.npz')):
    z = np.load(f); j = list(z['conds']).index('null'); A = z['opt'][:, j].copy(); Lg = z['lg'][:, j].copy()
    for a, i in enumerate(z['ids']): NL[int(i)] = (Lg[a], A[a])
    del A
LG['null'] = np.array([NL[int(i)][0] for i in ids], np.float64); OPT['null'] = np.stack([NL[int(i)][1] for i in ids])
BUD = sorted({int(k[1:]) for k in LG if k.startswith('B')}, reverse=True)
L = []; pr = lambda s: (L.append(s), print(s, flush=True))
def fmt(m, ci, p=3): return f'{m:+.{p}f} [{ci[0]:+.{p}f}, {ci[1]:+.{p}f}]'
def cnt(m, ci): return f'{m:+d} [{ci[0]:+.0f}, {ci[1]:+.0f}]'
right = {k: (LG[k].argmax(1) == y).astype(int) for k in LG}
evl = np.array([abs(r['ev'][1] - r['ev'][0]) if r['ev'][0] is not None else 0 for r in rows])
G = {'all': np.ones(n, bool), 'evidence <= 60 s': evl <= 60, 'evidence > 60 s': evl > 60}
pq = 'results/r65/an65_perq.csv'
if os.path.exists(pq):
    R65 = {int(r['id']): r for r in csv.DictReader(open(pq))}; tf = lambda c: np.array([R65[int(i)][c] == 'True' for i in ids])
    G['full-memory right, bounded wrong (strict)'] = tf('strict'); G['bounded right, full-memory wrong (reverse)'] = tf('reverse'); G['both right'] = tf('bothright')
    G['rest'] = ~(G['full-memory right, bounded wrong (strict)'] | G['bounded right, full-memory wrong (reverse)'] | G['both right'])
G = {k: v for k, v in G.items() if v.sum() > 0}
pr(f'# ovo-79 summary: {n} questions, {len(np.unique(g))} videos, budgets {BUD}')
pr('r75 replay of the fine baseline per video (M: n, max|dlg|, bitwise equal, argmax agree):')
for vr in vrows: pr(f"  {vr['video']}: {vr['cmp_r75']}")
pr('\n## Right counts (fine only / + all own-segment tokens / + all control-segment tokens); paired differences, video bootstrap 95%')
pr('| group | n | ' + ' | '.join(f'M={M}: fine / +own / +ctrl; +own-fine; +ctrl-fine; +own-+ctrl' for M in BUD) + ' |')
for nm, m in G.items():
    cells = []
    for M in BUD:
        b, o, c_ = right[f'B{M}'][m], right[f'own{M}'][m], right[f'ctrl{M}'][m]; gm = g[m]
        cells.append(f'{b.sum()} / {o.sum()} / {c_.sum()}; {cnt(*bsum(o - b, gm))}; {cnt(*bsum(c_ - b, gm))}; {cnt(*bsum(o - c_, gm))}')
    pr(f'| {nm} | {m.sum()} | ' + ' | '.join(cells) + ' |')
pr('\nfine store at smaller budget vs 8192 (fine only): ' + ', '.join(f'M={M} {cnt(*bsum(right[f"B{M}"] - right[f"B{BUD[0]}"], g))}' for M in BUD[1:]))
pr('+own at smaller budget vs fine 8192: ' + ', '.join(f'M={M} {cnt(*bsum(right[f"own{M}"] - right[f"B{BUD[0]}"], g))}' for M in BUD))
for M in BUD: pr(f"mean appended tokens per head (own/ctrl pooled), M={M}: {np.mean([vr['info'][str(M)]['added_per_head_mean'] for vr in vrows]):.0f}")
def task_ce(spec, M, li, tier):
    U, H = [], []
    for c in spec:
        k = c if c == 'null' else f'{c}{M}'; U.append(lsm(LG[k]))
        if tier == 'lin' and c != 'B': H.append(OPT[k][:, HL.index(li)].astype(np.float32))
    U = np.stack(U, -1); H = np.concatenate(H, -1) if H else None
    if H is not None: H = H - H.mean(1, keepdims=True)
    fid = fold_ids(g, NF, 0); P = np.zeros((n, 4))
    for f in range(NF):
        tr, te = np.where(fid != f)[0], np.where(fid == f)[0]; P[te] = lin_fold(U, H, y, g, tr, te)[0]
    return -np.log(P[np.arange(n), y] + 1e-12), (P.argmax(1) == y).astype(int)
from multiprocessing import Pool
TS = [(s, M, li, t) for M in BUD for li in (15, 19, 23) for t in ('lin',) for s in [('B',), ('B', 'null'), ('B', 'own'), ('B', 'ctrl')]] + \
     [(s, M, 19, 'score') for M in BUD for s in [('B',), ('B', 'null'), ('B', 'own'), ('B', 'ctrl')]]
def run(t): return t, task_ce(*t)
with Pool(int(os.environ.get('NPROC', '16'))) as pool: RES = dict(pool.map(run, TS))
pr('\n## Linear detection beyond the fine answer scores (nat/question, held-out by video; layer 19 main, 15/23 shown)')
for nm in ('all', 'evidence <= 60 s', 'evidence > 60 s', 'full-memory right, bounded wrong (strict)', 'both right'):
    if nm not in G: continue
    m = G[nm]; gm = g[m]
    for tier, lis in (('lin', (19, 15, 23)), ('score', (19,))):
        for li in lis:
            row = f'{nm} ({m.sum()} q) {tier} L{li}:'
            for M in BUD:
                cB = RES[(('B',), M, li, tier)][0][m]; cQ = RES[(('B', 'null'), M, li, tier)][0][m]; cO = RES[(('B', 'own'), M, li, tier)][0][m]; cC = RES[(('B', 'ctrl'), M, li, tier)][0][m]
                row += f' | M={M}: +own {fmt(*boot(cB - cO, gm))}, +ctrl {fmt(*boot(cB - cC, gm))}, question text {fmt(*boot(cB - cQ, gm))}, own-question text {fmt(*boot(cQ - cO, gm))}, own-ctrl {fmt(*boot(cC - cO, gm))}'
            pr(row)
open(f'{RD}/an79_out.txt', 'w').write('\n'.join(L) + '\n')
