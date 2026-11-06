"""ovo-78 usable-information probe + summary (diagnostic only, NOT method training). CPU.
Y = correct option; B = fine-path (H8192) answer scores; X = segment entries read through the frozen model (option-token mean states
+ answer scores of the read). Unpenalised: log-softmax answer scores of every condition in the set; penalised (L2, chosen by inner
3-fold grouped CV on the training videos, same grid for all sets): option-centred, standardised option states, projected on the
training row space (exact for isotropic L2). Outer 5-fold grouped by video. Tiers: score (answer scores only), lin, mlp.
Usage: p78.py overfit|main|an FEATDIR OUTDIR"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(k, '1')
import sys, json, glob, time, csv, numpy as np
from scipy.optimize import minimize
MODE, FD, OD = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(OD, exist_ok=True)
HL = [11, 15, 19, 23, 27]; MAINL = 19; GRID = [1e1, 1e2, 1e3, 1e4, 1e5]; NF = int(os.environ.get('NF', '5'))
D = {}
def load():
    P = [np.load(f) for f in sorted(glob.glob(f'{FD}/*.npz'))]; conds = list(P[0]['conds'])
    D['ids'] = np.concatenate([p['ids'] for p in P]); D['vid'] = np.concatenate([p['video'] for p in P]); D['y'] = np.concatenate([p['gt'] for p in P]).astype(int)
    D['ev'] = np.concatenate([p['ev'] for p in P]); D['conds'] = conds
    D['LG'] = {c: np.concatenate([p['lg'][:, j] for p in P]).astype(np.float64) for j, c in enumerate(conds)}
    D['OPT'] = {c: np.concatenate([p['opt'][:, j] for p in P]) for j, c in enumerate(conds)}
    D['s4n'] = list(P[0]['s4n']); D['s4'] = np.concatenate([p['s4'] for p in P]).astype(np.float64)
    D['segown'] = np.concatenate([p['segown'] for p in P]); D['clear'] = np.concatenate([p['ctrl_clear'] for p in P])
    if os.environ.get('GROUPQ'): D['vid'] = D['ids'].astype(str)   # smoke only (one video): group by question
def lsm(a): a = a - a.max(1, keepdims=True); return a - np.log(np.exp(a).sum(1, keepdims=True))
def build(spec, li, tier):
    U, H = [], []
    for c in spec:
        cc = 'B' if c == 'Bh' else c; U.append(lsm(D['LG'][cc]))
        if tier != 'score' and c != 'B': H.append(D['OPT'][cc][:, HL.index(li)].astype(np.float32))
    U = np.stack(U, -1); H = np.concatenate(H, -1) if H else None
    if H is not None: H = H - H.mean(1, keepdims=True)
    return U, H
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
def mlp_fold(U, H, y, g, tr, te, seeds=(0, 1, 2), hid=64, drop=0.2, lr=1e-3, wd=0.01, bs=32, maxep=100, pat=10, overfit=False):
    import torch, torch.nn as nn
    torch.set_num_threads(1)
    if H is None: w = fit(U[tr], None, y[tr], 1.0); return pred(U[te], None, w), None
    Htr, Hte = proj(H, tr, te); Utr, Ute = U[tr], U[te]; ytr, gtr = y[tr], g[tr]; Ps = []; info = []; w0 = fit(Utr, None, ytr, 1.0)
    class Net(nn.Module):
        def __init__(s, d, nu):
            super().__init__(); s.m = nn.Sequential(nn.Linear(d, hid), nn.GELU(), nn.Dropout(0.0 if overfit else drop), nn.Linear(hid, 1)); s.a = nn.Linear(nu, 1, bias=False); nn.init.zeros_(s.a.weight)
        def forward(s, h, u): return s.m(h).squeeze(-1) + s.a(u).squeeze(-1)
    T = lambda A: torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32))
    Ht, Ut, yt = T(Htr), T(Utr), torch.from_numpy(ytr.astype(np.int64)); lossf = nn.CrossEntropyLoss()
    for sd_ in seeds:
        torch.manual_seed(sd_); rng = np.random.default_rng(sd_); net = Net(Htr.shape[-1], U.shape[-1])
        with torch.no_grad():   # v2: start at the training-fold linear fit of the unpenalised scores, MLP head at zero -> learns only the residual
            net.a.weight[:] = torch.from_numpy(w0.astype(np.float32))[None]; nn.init.zeros_(net.m[-1].weight); nn.init.zeros_(net.m[-1].bias)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        if overfit: tr_i = va_i = np.arange(len(ytr))
        else:
            ug = np.unique(gtr); rng.shuffle(ug); vg = ug[:max(1, int(round(0.2 * len(ug))))]; va_i = np.where(np.isin(gtr, vg))[0]; tr_i = np.where(~np.isin(gtr, vg))[0]
        best, bst, bad, epb = 1e9, None, 0, 0
        for ep in range(maxep):
            net.train(); perm = rng.permutation(tr_i)
            for s in range(0, len(perm), bs):
                j = torch.from_numpy(perm[s:s + bs]); opt.zero_grad(); loss = lossf(net(Ht[j], Ut[j]), yt[j]); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad(): v = float(lossf(net(Ht[va_i], Ut[va_i]), yt[va_i]))
            if v < best - 1e-4: best, bst, bad, epb = v, {k: t.clone() for k, t in net.state_dict().items()}, 0, ep
            else:
                bad += 1
                if bad >= pat and not overfit: break
        net.load_state_dict(bst); net.eval()
        with torch.no_grad(): Ps.append(softmax(net(T(Hte), T(Ute)).numpy().astype(np.float64)))
        info.append((epb, best))
    return np.mean(Ps, 0), info
def run_task(t):
    spec, li, tier, shuf, ntr, rep = t; t0 = time.time()
    U, H = build(list(spec), li, tier); y = D['y'].copy(); g = D['vid']
    if shuf is not None: y = np.random.default_rng(shuf).integers(0, 4, size=len(y))
    fid = fold_ids(g, NF, 0); P = np.zeros((len(y), 4)); l2s = []
    for f in range(NF):
        tr, te = np.where(fid != f)[0], np.where(fid == f)[0]
        if ntr is not None: tr = np.sort(np.random.default_rng(100 * rep + f).permutation(tr)[:ntr])
        p, l2 = (mlp_fold if tier == 'mlp' else lin_fold)(U, H, y, g, tr, te); P[te] = p; l2s.append(l2)
    return t, P, y, l2s, time.time() - t0
XO = ['ph8', 'ph32', 'cap8', 'cap32']
def tasks():
    T = []; XC = [f'{x}_{s}' for x in XO for s in ('own', 'same', 'oth')] + [f'{f}{k}_{s}' for f in ('fine', 'fx') for k in (8, 32) for s in ('own', 'same')] + ['full_own', 'full_same']
    specs = [('B',), ('null',), ('B', 'null'), ('Bh',), ('Bh', 'ph32_own'), ('Bh', 'ph32_oth'), ('Bh', 'cap32_own'), ('Bh', 'cap32_oth')]
    for c in XC: specs += [(c,), ('B', c)]
    for k in (8, 32):
        for x in ('ph', 'cap'): specs += [('B', f'fine{k}_own', f'{x}{k}_own'), ('B', f'fine{k}_own', f'{x}{k}_oth'), ('B', f'fx{k}_own', f'{x}{k}_own')]
    for s in specs:
        for li in HL: T.append((s, li, 'lin', None, None, 0))
        T.append((s, MAINL, 'score', None, None, 0))
    for s in [('B',), ('B', 'ph32_own'), ('B', 'cap32_own'), ('B', 'fine32_own'), ('B', 'fx32_own'), ('B', 'full_own')]:
        for sd in (1, 2, 3):
            for tier in ('lin', 'score'): T.append((s, MAINL, tier, sd, None, 0))
    MS = [('B',), ('B', 'fx32_own'), ('B', 'ph32_own'), ('B', 'ph32_same'), ('B', 'ph32_oth'), ('B', 'cap32_own'), ('B', 'cap32_same'), ('B', 'cap32_oth'), ('B', 'fine32_own'),
          ('B', 'fine32_own', 'ph32_own'), ('B', 'fine32_own', 'cap32_own'), ('B', 'full_own'), ('B', 'full_same'), ('Bh',)]
    for li in (15, 19, 23):
        for s in MS: T.append((s, li, 'mlp', None, None, 0))
        T.append((('B', 'ph32_own'), li, 'mlp', 1, None, 0)); T.append((('Bh',), li, 'mlp', 1, None, 0))
    for s in [('B',), ('B', 'ph32_own'), ('B', 'ph32_oth'), ('B', 'cap32_own'), ('B', 'cap32_oth'), ('B', 'fx32_own')]:
        for n in (50, 100, 150, 200):
            for rep in range(3): T.append((s, MAINL, 'lin', None, n, rep))
    return T
def key(t): return '|'.join(['+'.join(t[0])] + [str(u) for u in t[1:]])
def overfit():
    load(); y = D['y']; NO = min(80, len(y)); idx = np.random.default_rng(0).permutation(len(y))[:NO]
    for spec in [('B', 'ph32_own'), ('ph32_own',), ('B', 'cap32_own')]:
        U, H = build(list(spec), MAINL, 'lin'); Ht, _ = proj(H, idx, idx)
        w = fit(U[idx], Ht, y[idx], 1e-3, maxiter=3000); p = pred(U[idx], Ht, w); cel = -np.log(p[np.arange(NO), y[idx]]).mean()
        P, info = mlp_fold(U, H, y, D['vid'], idx, idx, seeds=(0,), maxep=300, overfit=True); cem = -np.log(P[np.arange(NO), y[idx]] + 1e-12).mean()
        print(f'OVERFIT {NO} q layer {MAINL} {"+".join(spec)}: linear train CE {cel:.4f} | MLP train CE {cem:.4f}', flush=True)
    t0 = time.time(); t, P, yy, l2s, dt = run_task((('B', 'ph32_own'), MAINL, 'lin', None, None, 0))
    print('TIMING one lin task', round(dt, 1), 's; heldout CE', round(float(-np.log(P[np.arange(len(yy)), yy]).mean()), 4), 'l2', l2s, flush=True)
def main():
    from multiprocessing import Pool
    load(); T = tasks(); T.sort(key=lambda t: (t[2] != 'mlp', t[4] is not None)); out = {}; t0 = time.time()
    with Pool(int(os.environ.get('NPROC', '32'))) as pool:
        for k, (t, P, y, l2s, dt) in enumerate(pool.imap_unordered(run_task, T)):
            out[key(t)] = dict(P=P.tolist(), y=y.tolist(), l2=l2s)
            if k % 25 == 0: print(f'{k}/{len(T)} {time.time() - t0:.0f}s last {key(t)} {dt:.0f}s', flush=True)
    json.dump(out, open(f'{OD}/oof78.json', 'w')); print('MAIN_DONE', len(out), f'{time.time() - t0:.0f}s', flush=True)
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
def an():
    load(); O = json.load(open(f'{OD}/oof78.json')); g = D['vid']; y = D['y']; n = len(y); L = []
    pr = lambda s: (L.append(s), print(s, flush=True))
    def ce(spec, li=MAINL, tier='lin', shuf=None, mask=None):
        k = key((tuple(spec), li, tier, shuf, None, 0)); r = O[k]; P = np.array(r['P']); yy = np.array(r['y']); return -np.log(P[np.arange(len(yy)), yy] + 1e-12), (P.argmax(1) == yy).astype(int)
    def fmt(m, ci, p=3): return f'{m:+.{p}f} [{ci[0]:+.{p}f}, {ci[1]:+.{p}f}]'
    def cnt(m, ci): return f'{m:+d} [{ci[0]:+.0f}, {ci[1]:+.0f}]'
    pr(f'# ovo-78 summary  n={n} questions, {len(np.unique(g))} videos; uniform CE {np.log(4):.3f} nat')
    for tier, li in [('lin', MAINL), ('score', MAINL), ('mlp', MAINL)]:
        pr(f'\n## Main table: tier {tier}, layer {li} (nat/question; held-out probe right counts)')
        ceB, rB = ce(('B',), li, tier); pr(f'B only: CE {ceB.mean():.4f}, right {rB.sum()}')
        for x in (XO if tier != 'mlp' else ['ph32', 'cap32']):
            k_ = '8' if x.endswith('8') and not x.endswith('32') else '32'
            try: ceO, rO = ce(('B', f'{x}_own'), li, tier)
            except KeyError: continue
            row = f'{x}: CE(B+own) {ceO.mean():.4f} | gain vs B {fmt(*boot(ceB - ceO, g))} | right {rO.sum()} ({cnt(*bsum(rO - rB, g))})'
            for c2, lab in ((f'{x}_oth', 'own-vs-other-video'), (f'{x}_same', 'own-vs-same-video-other-seg'), (f'fine{k_}_own', 'own-vs-same-byte-fine-kept'), (f'fx{k_}_own', 'own-vs-same-byte-fine-not-kept')):
                try: ce2, _ = ce(('B', c2), li, tier); row += f' | {lab} {fmt(*boot(ce2 - ceO, g))}'
                except KeyError: pass
            try: ceF, _ = ce(('B', f'fine{k_}_own'), li, tier); ceFX, _ = ce(('B', f'fine{k_}_own', f'{x}_own'), li, tier); ceFXo, _ = ce(('B', f'fine{k_}_own', f'{x}_oth'), li, tier)
            except KeyError: ceF = None
            if ceF is not None: row += f' | B+fine -> B+fine+own {fmt(*boot(ceF - ceFX, g))} (other-video in same slot {fmt(*boot(ceF - ceFXo, g))})'
            try: cx1, _ = ce(('B', f'fx{k_}_own'), li, tier); cx2, _ = ce(('B', f'fx{k_}_own', f'{x}_own'), li, tier); row += f' | B+fx -> B+fx+own {fmt(*boot(cx1 - cx2, g))}'
            except KeyError: pass
            pr(row)
        for c in ('fine8_own', 'fine32_own', 'fine32_same', 'fx8_own', 'fx32_own', 'fx32_same', 'full_own', 'full_same', 'null'):
            try: cc, rc = ce(('B', c), li, tier); pr(f'B+{c}: CE {cc.mean():.4f} gain vs B {fmt(*boot(ceB - cc, g))} right {rc.sum()} ({cnt(*bsum(rc - rB, g))})')
            except KeyError: pass
    pr('\n## Selectivity (layer 19): gain vs B with true labels minus mean gain with shuffled labels (3 seeds)')
    for tier in ('lin', 'score'):
        ceB, _ = ce(('B',), MAINL, tier)
        for c in ('ph32_own', 'cap32_own', 'fine32_own', 'fx32_own', 'full_own'):
            cX, _ = ce(('B', c), MAINL, tier); ds = np.mean([ce(('B',), MAINL, tier, s)[0] - ce(('B', c), MAINL, tier, s)[0] for s in (1, 2, 3)], 0)
            pr(f'{tier} {c}: true gain {(ceB - cX).mean():+.4f}, shuffled gain {ds.mean():+.4f}, selectivity {fmt(*boot((ceB - cX) - ds, g))}')
    pr('\n## Per layer (lin): gain vs B | own vs other video | own vs same-byte fine not kept (fx)')
    for x in ('ph32', 'cap32', 'ph8', 'cap8'):
        for li in HL:
            ceB, _ = ce(('B',), li); cO, _ = ce(('B', f'{x}_own'), li); cT, _ = ce(('B', f'{x}_oth'), li); cF, _ = ce(('B', 'fx' + ('8' if x.endswith('8') else '32') + '_own'), li)
            pr(f'{x} L{li}: {fmt(*boot(ceB - cO, g))} | {fmt(*boot(cT - cO, g))} | {fmt(*boot(cF - cO, g))}')
    pr('\n## X alone and question text alone (lin, layer 19): CE, right')
    for c in ['null'] + [f'{x}_{s}' for x in ('ph32', 'cap32') for s in ('own', 'same', 'oth')] + ['fine32_own', 'fine32_same', 'fx32_own', 'fx32_same', 'full_own', 'full_same']:
        cc, rc = ce((c,)); pr(f'{c}: CE {cc.mean():.4f}, right {rc.sum()}')
    pr('\n## Richer baseline Bh = fine-path scores + fine-path option states (lin, layer 19)')
    cBh, rBh = ce(('Bh',)); pr(f'Bh: CE {cBh.mean():.4f} right {rBh.sum()}')
    for c in ('ph32_own', 'ph32_oth', 'cap32_own', 'cap32_oth'):
        cc, rc = ce(('Bh', c)); pr(f'Bh+{c}: gain vs Bh {fmt(*boot(cBh - cc, g))}, right {rc.sum()} ({cnt(*bsum(rc - rBh, g))})')
    pr('\n## Learning curve (lin, layer 19): held-out CE by training questions per fold (mean of 3 draws); full = all training folds')
    for s in [('B',), ('B', 'ph32_own'), ('B', 'ph32_oth'), ('B', 'cap32_own'), ('B', 'cap32_oth'), ('B', 'fx32_own')]:
        row = '+'.join(s) + ':'
        for nn_ in (50, 100, 150, 200):
            v = np.mean([np.mean(-np.log(np.array(O[key((s, MAINL, 'lin', None, nn_, r))]['P'])[np.arange(n), y] + 1e-12)) for r in range(3)]); row += f' {nn_}:{v:.4f}'
        row += f' full:{ce(s)[0].mean():.4f}'; pr(row)
    pr('\n## Subgroups (lin, layer 19): gain vs B | own vs other video')
    evl = D['ev'][:, 1] - D['ev'][:, 0]
    grp = {'evidence <= 60 s': evl <= 60, 'evidence > 60 s': evl > 60}
    pq = f'results/r65/an65_perq.csv'
    if os.path.exists(pq):
        R = {int(r['id']): r for r in csv.DictReader(open(pq))}; tf = lambda i, c: R[int(i)][c] == 'True'
        grp['full-memory right, limited wrong (strict)'] = np.array([tf(i, 'strict') for i in D['ids']])
        grp['limited right, full-memory wrong (reverse)'] = np.array([tf(i, 'reverse') for i in D['ids']])
        grp['both right'] = np.array([tf(i, 'bothright') for i in D['ids']])
        grp['rest'] = ~(grp['full-memory right, limited wrong (strict)'] | grp['limited right, full-memory wrong (reverse)'] | grp['both right'])
    for x in ('ph32', 'cap32'):
        ceB, rB = ce(('B',)); cO, rO = ce(('B', f'{x}_own')); cT, _ = ce(('B', f'{x}_oth'))
        for nm, m in grp.items():
            pr(f'{x} {nm} ({m.sum()} q): {fmt(*boot((ceB - cO)[m], g[m]))} | {fmt(*boot((cT - cO)[m], g[m]))} | right diff {cnt(*bsum((rO - rB)[m], g[m]))}')
    pr('\n## Training-free reads (argmax of the read answer scores), right out of %d' % n)
    for c in D['conds']: pr(f'{c}: {int((D["LG"][c].argmax(1) == y).sum())}')
    pr('\n## Step 4 (no training): 8,192 fine store + 32 extra entries per head and layer; right counts vs B')
    rB = (D['LG']['B'].argmax(1) == y).astype(int); pr(f'B (fine 8,192): {rB.sum()}')
    for j, nm in enumerate(D['s4n']):
        r = (D['s4'][:, j].argmax(1) == y).astype(int); pr(f'+{nm}: {r.sum()} ({cnt(*bsum(r - rB, g))}); changed answers {int((D["s4"][:, j].argmax(1) != D["LG"]["B"].argmax(1)).sum())}')
    for a_, b_ in (('ph32_own', 'ph32_ctrl'), ('cap32_own', 'cap32_ctrl'), ('ph32_own', 'fx32_own'), ('cap32_own', 'fx32_own'), ('fx32_own', 'fx32_ctrl')):
        ra = (D['s4'][:, D['s4n'].index(a_)].argmax(1) == y).astype(int); rb = (D['s4'][:, D['s4n'].index(b_)].argmax(1) == y).astype(int); pr(f'{a_} - {b_}: {cnt(*bsum(ra - rb, g))}')
    pr(f'\nsegments: own length mean {np.mean(D["segown"][:, 1] - D["segown"][:, 0]):.1f} s; control clear of the whole evidence for {int((D["clear"] == 1).sum())}/{n} q')
    # ---------------- pre-registered decision (lead rule, 2026-11-05) ----------------
    evl = D['ev'][:, 1] - D['ev'][:, 0]
    for mname, mask in (('evidence <= 60 s (segment saw every evidence frame; main)', evl <= 60), ('all questions', np.ones(n, bool))):
        pr(f'\n## DECISION on {mname}: {mask.sum()} q (probe fitted on all {n} q; lin, layer {MAINL})')
        mask = mask & (D['clear'] >= 0)   # drop questions whose same-video control fell back to an unchecked position
        gm = g[mask]; ceB = ce(('B',))[0][mask]; cFull = ce(('B', 'full_own'))[0][mask]; cFullS = ce(('B', 'full_same'))[0][mask]
        pc = boot(ceB - cFull, gm); pcs = boot(cFullS - cFull, gm)
        pos_ok = pc[1][0] > 0
        pr(f'positive control (all segment tokens, no compression): gain vs B {fmt(*pc)}; own vs same-video other segment {fmt(*pcs)} -> {"passes" if pos_ok else "FAILS"}')
        for x in ('ph32', 'cap32', 'ph8', 'cap8'):
            k_ = '8' if x.endswith('8') else '32'; cX = ce(('B', f'{x}_own'))[0][mask]
            a = boot(ceB - cX, gm); b1 = boot(ce(('B', f'{x}_same'))[0][mask] - cX, gm); b2 = boot(ce(('B', f'{x}_oth'))[0][mask] - cX, gm)
            c1 = boot(ce(('B', f'fine{k_}_own'))[0][mask] - cX, gm); c2 = boot(ce(('B', f'fx{k_}_own'))[0][mask] - cX, gm)
            lc = {}
            try:
                for nn_ in (150, 200):
                    lb = np.mean([-np.log(np.array(O[key((('B',), MAINL, 'lin', None, nn_, r))]['P'])[np.arange(n), y] + 1e-12) for r in range(3)], 0)
                    lx = np.mean([-np.log(np.array(O[key((('B', f'{x}_own'), MAINL, 'lin', None, nn_, r))]['P'])[np.arange(n), y] + 1e-12) for r in range(3)], 0)
                    lc[nn_] = float((lb - lx)[mask].mean())
            except KeyError: pass
            lc150 = lc.get(150)
            rising = len(lc) == 2 and a[0] > 0 and a[0] > lc[200] > lc[150]   # gain grows monotonically over 150 -> 200 -> all training questions
            okA = a[1][0] > 0; okB = b1[1][0] > 0 and b2[1][0] > 0; okC = c1[0] >= 0
            if not pos_ok or rising: verdict = 'not measurable at this data size'
            else: verdict = 'HAS answer info beyond the fine path' if (okA and okB and okC) else 'NONE'
            pr(f'{x}: (a) gain vs B {fmt(*a)} {"ok" if okA else "no"} | (b) vs same-video other seg {fmt(*b1)}, vs other video {fmt(*b2)} {"ok" if okB else "no"} | '
               f'(c) vs same-byte kept fine {fmt(*c1)} {"ok" if okC else "no"} (vs same-byte not-kept fine {fmt(*c2)}) | gain at 150 / 200 train q {[round(lc[k], 4) for k in sorted(lc)]} '
               f'{"(still rising)" if rising else ""} -> {verdict}')
    # ---------------- formula check (direction 2) ----------------
    FF = sorted(glob.glob(f'{OD}/fchk/*.npz'))
    if FF:
        Z = [np.load(f) for f in FF]; Mn = list(Z[0]['metrics']); Ly = list(Z[0]['layers']); A = np.concatenate([z['out'] for z in Z]); NKp = np.concatenate([z['nkept'] for z in Z])
        qv = np.concatenate([np.full(len(z['ids']), i) for i, z in enumerate(Z)])
        pr(f'\n## Formula check: {len(FF)} videos {[os.path.basename(f)[:-4] for f in FF]}, {len(A)} q (own segment), basis from another video: {[int(1 - z["basis_from_same_video"]) for z in Z]}; '
           f'r = {int(Z[0]["rr"])}, extra fine entries = {int(Z[0]["nextra"])}; 95% CI by question bootstrap (too few videos for a video bootstrap)')
        pr('error per question = mean over 16 query heads; last suffix token. Columns: |log Z error| gauss / kept only / kept + count weight / kept + extra | read-out relative error gauss / mean only / kept / kept + extra')
        qb = np.arange(len(A))
        for a_, li in enumerate(Ly):
            has = (NKp[:, a_] > 0).all(1); row = f'layer {li} (segment tokens kept in every head: {has.sum()}/{len(A)} q):'
            for m in ('err_lz_gauss', 'err_lz_kept', 'err_lz_keptw', 'err_lz_more', 'err_ro_gauss', 'err_ro_mean', 'err_ro_kept', 'err_ro_more'):
                v_ = np.nanmean(A[:, a_, :, 0, Mn.index(m)], 1); ok = ~np.isnan(v_); r_ = boot(v_[ok], qb[ok]); row += f' {m[4:]} {r_[0]:.3f} [{r_[1][0]:.3f}, {r_[1][1]:.3f}] |'
            pr(row)
            for m1, m2 in (('err_lz_gauss', 'err_lz_kept'), ('err_lz_gauss', 'err_lz_more'), ('err_ro_gauss', 'err_ro_kept'), ('err_ro_gauss', 'err_ro_more')):
                d1 = np.nanmean(A[:, a_, :, 0, Mn.index(m1)], 1) - np.nanmean(A[:, a_, :, 0, Mn.index(m2)], 1); ok = ~np.isnan(d1)
                pr(f'   {m1[4:]} - {m2[4:]}: {fmt(*boot(d1[ok], qb[ok]))} ({ok.sum()} q)')
    open(f'{OD}/an78_out.txt', 'w').write('\n'.join(L) + '\n')
def mlpfix():
    from multiprocessing import Pool
    load(); T = [t for t in tasks() if t[2] == 'mlp']; out = json.load(open(f'{OD}/oof78.json')); t0 = time.time()
    json.dump({k: v for k, v in out.items() if '|mlp|' in k}, open(f'{OD}/oof78_mlp_v1_zero_init.json', 'w'))
    with Pool(int(os.environ.get('NPROC', '32'))) as pool:
        for k, (t, P, y, l2s, dt) in enumerate(pool.imap_unordered(run_task, T)): out[key(t)] = dict(P=P.tolist(), y=y.tolist(), l2=l2s)
    json.dump(out, open(f'{OD}/oof78.json', 'w')); print('MLPFIX_DONE', len(T), f'{time.time() - t0:.0f}s', flush=True)
if __name__ == '__main__':
    {'overfit': overfit, 'main': main, 'an': an, 'mlpfix': mlpfix}[MODE]()
