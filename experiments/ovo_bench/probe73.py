# ovo-73 可用信息探针（诊断用，不作方法训练）：全记住运行的答案后缀末位隐藏状态里，正确选项的信息还在不在
import os, sys, json, csv, time, glob
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[v] = '1'
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
OUT = f'{R}/results/r73'; os.makedirs(OUT, exist_ok=True)
LAYERS = [11, 15, 19, 23, 27, 31]; L2S = [1000., 10000., 100000.]; NL_LAYERS = [15, 19, 23]
SMOKE = '--smoke' in sys.argv; NPROC = int(os.environ.get('NPROC', '8'))

# ---------------- kernel.py（usable-information-probe，原样复制） ----------------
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
def cond_info_ci(ce_base, ce_full, groups, B=2000, seed=0):
    d = np.asarray(ce_base) - np.asarray(ce_full); groups = np.asarray(groups)
    ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        pick = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        bs.append(d[pick].mean())
    return float(d.mean()), np.percentile(bs, [2.5, 97.5])
def shuffle_labels(y, n_opt=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_opt, size=len(y))
# ---------------- 等价的快速实现（每个选项一组权重 = kernel 的共享 w 作用在分块特征上） ----------------
def blockify(Z, K=4):
    n, r = Z.shape; Z1 = np.concatenate([Z, np.ones((n, 1))], 1); D = r + 1
    X = np.zeros((n, K, K * D))
    for k in range(K): X[:, k, k * D:(k + 1) * D] = Z1
    return X
def fast_fit(Z, y, l2, maxiter=500, K=4):
    from scipy.optimize import minimize
    n = len(y); Z1 = np.concatenate([Z, np.ones((n, 1))], 1); D = Z1.shape[1]; Y = np.eye(K)[y]
    def f(wf):
        W = wf.reshape(K, D); s = Z1 @ W.T; s = s - s.max(1, keepdims=True)
        p = np.exp(s); p /= p.sum(1, keepdims=True)
        ce = -np.log(p[np.arange(n), y] + 1e-12).mean() + 0.5 * l2 * (wf @ wf) / n
        g = ((p - Y).T @ Z1) / n + l2 * W / n
        return ce, g.ravel()
    return minimize(f, np.zeros(K * D), jac=True, method='L-BFGS-B', options={'maxiter': maxiter}).x.reshape(K, D)
def fast_logp(Z, W):
    s = np.concatenate([Z, np.ones((len(Z), 1))], 1) @ W.T; s = s - s.max(1, keepdims=True)
    return s - np.log(np.exp(s).sum(1, keepdims=True))
def proj(Xtr, Xte):
    """按训练折标准化，再投到训练矩阵的行空间（全部非零主成分）。对 L2 逻辑回归是精确等价变换。"""
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd; B = (Xte - mu) / sd
    U, S, Vt = np.linalg.svd(A, full_matrices=False); k = int((S > S[0] * 1e-6).sum()); V = Vt[:k].T
    return A @ V, B @ V
def fold_ids(groups, folds=5, seed=0):     # 与 kernel heldout_ce 相同的按视频分折
    ug = np.unique(groups); rng = np.random.default_rng(seed); rng.shuffle(ug)
    fo = {g: i % folds for i, g in enumerate(ug)}; return np.array([fo[g] for g in groups])

# ---------------- 数据 ----------------
def load():
    cache = f'{OUT}/feats73.npz'
    rows = []
    for run in ['r38', 'r40']:
        rec = {}
        for fn in sorted(glob.glob(f'{R}/results/{run}/full_p*.jsonl')):
            for line in open(fn):
                d = json.loads(line); rec[d['id']] = d
        for d in csv.DictReader(open(f'{R}/results/{run}/an38_perq.csv')):
            i = int(d['id']); p = f'{R}/results/{run}/npz/{i}_full.npz'
            if os.path.exists(p) and i in rec: rows.append((run, i, d, rec[i], p))
    meta = dict(run=np.array([r[0] for r in rows]), id=np.array([r[1] for r in rows]),
                video=np.array([r[2]['video'] for r in rows]), gt=np.array([int(r[2]['gt']) for r in rows]),
                **{k: np.array([int(r[2][k]) for r in rows]) for k in 'FCOQ'},
                **{f'lg{k}': np.array([r[3][f'lg{k}'] for r in rows], float) for k in 'FCOQ'},
                lensF=np.array([r[3]['lensF'] for r in rows], float))
    if os.path.exists(cache):
        z = np.load(cache); feats = {c: {L: z[f'{c}{L}'].astype(np.float32) for L in LAYERS} for c in 'FCOQ'}
    else:
        feats = {c: {L: np.zeros((len(rows), 4096), np.float32) for L in LAYERS} for c in 'FCOQ'}
        for j, r in enumerate(rows):
            z = np.load(r[4])
            for c in 'FCOQ':
                a = z[f'res{c}']
                for L in LAYERS: feats[c][L][j] = a[L]
        np.savez(cache, **{f'{c}{L}': feats[c][L].astype(np.float16) for c in 'FCOQ' for L in LAYERS})
    return meta, feats
META, FEATS = load()
N = len(META['gt']); Y = META['gt']; G = META['video']; FID = fold_ids(G)
D1 = (META['F'] == 0) & (META['C'] == 1); BR = (META['F'] == 1) & (META['C'] == 1)
rng = np.random.default_rng(7); PERM = np.zeros(N, int)            # 别的视频的全记住表示（每题配一个别的视频的题）
for i in range(N): PERM[i] = rng.choice(np.where(G != G[i])[0])
def X_of(cond, L):
    f = lambda c: FEATS[c][L]
    return {'Q': f('Q'), 'F': f('F'), 'O': f('O'), 'C': f('C'),
            'QF': np.concatenate([f('Q'), f('F')], 1), 'QFo': np.concatenate([f('Q'), f('F')[PERM]], 1),
            'QO': np.concatenate([f('Q'), f('O')], 1), 'QC': np.concatenate([f('Q'), f('C')], 1)}[cond]

# ---------------- 任务 ----------------
def lin_task(a):
    cond, L, l2, sh = a; X = X_of(cond, L); y = Y if sh < 0 else shuffle_labels(Y, seed=sh)
    LP = np.zeros((N, 4))
    for f in range(5):
        tr, te = FID != f, FID == f; Ztr, Zte = proj(X[tr], X[te])
        LP[te] = fast_logp(Zte, fast_fit(Ztr, y[tr], l2))
    return a, LP
def mlp_task(a):
    import torch, torch.nn as nn; torch.set_num_threads(1)
    cond, L, sh = a; X = X_of(cond, L); y = Y if sh < 0 else shuffle_labels(Y, seed=sh)
    P = np.zeros((N, 4))
    for f in range(5):
        tr = np.where(FID != f)[0]; te = np.where(FID == f)[0]
        vids = np.unique(G[tr]); r = np.random.default_rng(100 + f); r.shuffle(vids); vv = set(vids[:max(1, len(vids) // 5)])
        isv = np.array([g in vv for g in G[tr]]); trn, val = tr[~isv], tr[isv]
        Zt, Zr = proj(X[trn], X[np.concatenate([val, te])]); sc = np.sqrt(Zt.shape[1] / X.shape[1])
        Zt = torch.tensor(Zt * sc, dtype=torch.float32); Zr = torch.tensor(Zr * sc, dtype=torch.float32)
        Zv, Ze = Zr[:len(val)], Zr[len(val):]; yt = torch.tensor(y[trn]); yv = torch.tensor(y[val])
        acc = np.zeros((len(te), 4))
        for s in range(3):
            torch.manual_seed(s)
            m = nn.Sequential(nn.Linear(Zt.shape[1], 256), nn.GELU(), nn.Linear(256, 4))
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01); best, bst, bad = 1e9, None, 0
            for ep in range(50):
                m.train(); perm = torch.randperm(len(yt))
                for b in range(0, len(yt), 32):
                    ix = perm[b:b + 32]; opt.zero_grad(); nn.functional.cross_entropy(m(Zt[ix]), yt[ix]).backward(); opt.step()
                m.eval()
                with torch.no_grad(): v = nn.functional.cross_entropy(m(Zv), yv).item()
                if v < best - 1e-4: best, bst, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad >= 5: break
            m.load_state_dict(bst)
            with torch.no_grad(): acc += torch.softmax(m(Ze), -1).numpy()
        P[te] = acc / 3
    return a, np.log(P + 1e-12)
def lc_task(a):
    cond, L, l2, seed = a; X = X_of(cond, L); out = []
    ug = np.unique(G); r = np.random.default_rng(seed); r.shuffle(ug)
    te = np.isin(G, ug[:int(len(ug) * 0.3)]); pool = np.where(~te)[0]; r.shuffle(pool)
    for s in [50, 100, 200, 300, 400]:
        if s > len(pool): break
        tr = pool[:s]; Ztr, Zte = proj(X[tr], X[te]); lp = fast_logp(Zte, fast_fit(Ztr, Y[tr], l2))
        ce = -lp[np.arange(te.sum()), Y[te]]; out.append((s, ce.mean(), ce[D1[te]].mean(), int(D1[te].sum())))
    return a, out
def oc_task(a):
    cond, L, l2 = a; X = X_of(cond, L)
    fr = [0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
    ug = np.unique(G); r = np.random.default_rng(0); r.shuffle(ug)
    order = np.concatenate([np.where(G == g)[0] for g in ug]); cuts = [max(1, int(f * N)) for f in fr]
    tot = cuts[0] * np.log(4)
    for s0, s1 in zip(cuts[:-1], cuts[1:]):
        tr, te = order[:s0], order[s0:s1]; Ztr, Zte = proj(X[tr], X[te])
        tot += -fast_logp(Zte, fast_fit(Ztr, Y[tr], l2))[np.arange(len(te)), Y[te]].sum()
    return a, float(tot)

def pmap(fn, args):
    with ProcessPoolExecutor(NPROC) as ex: return dict(ex.map(fn, args))
def ce_of(LP, y=Y): return -LP[np.arange(N), y]
def acc_of(LP, y=Y): return (LP.argmax(1) == y).astype(float)
def prior_ce():
    out = np.zeros(N)
    for f in range(5):
        tr, te = FID != f, FID == f; p = (np.bincount(Y[tr], minlength=4) + 1) / (tr.sum() + 4); out[te] = -np.log(p[Y[te]])
    return out
def softmax_ce(lg):
    s = lg - lg.max(1, keepdims=True); lp = s - np.log(np.exp(s).sum(1, keepdims=True)); return -lp[np.arange(N), Y], (lg.argmax(1) == Y)
def ci(a, b, m):  # mean(a-b) on subset m, video bootstrap
    d, (lo, hi) = cond_info_ci(a[m], b[m], G[m]); return f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]'
def cnt(a, b, m):
    d, (lo, hi) = cond_info_ci(a[m], b[m], G[m]); n = m.sum(); return f'{d*n:+.0f} [{lo*n:+.0f}, {hi*n:+.0f}]'

P = print; LOG = []
def W(s=''):
    print(s, flush=True); LOG.append(s)
if __name__ == '__main__':
    t0 = time.time()
    W(f'# ovo-73 汇总（脚本输出）\n题数 {N}，视频 {len(np.unique(G))}；全记住答错且片段答对 {D1.sum()}（{len(np.unique(G[D1]))} 个视频），两者都对 {BR.sum()}，其余 {N-D1.sum()-BR.sum()}')
    # 检查 0：存盘 logits 与分组列一致
    W(f'检查：全记住 logits 取最大 == 正确选项 与 F 列一致 {np.mean((META["lgF"].argmax(1)==Y)==(META["F"]==1)):.4f}；片段 {np.mean((META["lgC"].argmax(1)==Y)==(META["C"]==1)):.4f}；只问题 {np.mean((META["lgQ"].argmax(1)==Y)==(META["Q"]==1)):.4f}')
    W(f'选项分布（正确选项 A-D）：{np.bincount(Y, minlength=4).tolist()}')
    # 检查 1：快速实现 == kernel 实现
    Xs = X_of('QF', 19)[:60]; Zt, _ = proj(Xs, Xs[:2])
    w1 = mc_linear_fit(blockify(Zt), Y[:60], 1000.); w2 = fast_fit(Zt, Y[:60], 1000.).ravel()
    W(f'检查：快速实现与 kernel mc_linear_fit 的交叉熵差 {np.abs(mc_linear_ce(blockify(Zt), Y[:60], w1) - (-fast_logp(Zt, w2.reshape(4,-1))[np.arange(60), Y[:60]])).max():.2e}')
    # 检查 2：过拟合 80 个样本
    ix = np.arange(80)
    for cond in ['QF', 'Q']:
        Zt, _ = proj(X_of(cond, 19)[ix], X_of(cond, 19)[:2]); lp = fast_logp(Zt, fast_fit(Zt, Y[ix], 1e-3, maxiter=2000))
        W(f'过拟合检查（第 19 层 {cond}，80 样本，线性，l2=1e-3）：训练交叉熵 {-lp[np.arange(80), Y[ix]].mean():.4f}')
    import torch, torch.nn as nn; torch.manual_seed(0)
    Zt, _ = proj(X_of('QF', 19)[ix], X_of('QF', 19)[:2]); Zt = torch.tensor(Zt * np.sqrt(Zt.shape[1] / 8192), dtype=torch.float32); yt = torch.tensor(Y[ix])
    m = nn.Sequential(nn.Linear(Zt.shape[1], 256), nn.GELU(), nn.Linear(256, 4)); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
    for ep in range(300):
        opt.zero_grad(); l = nn.functional.cross_entropy(m(Zt), yt); l.backward(); opt.step()
    W(f'过拟合检查（第 19 层 QF，80 样本，小非线性，300 步）：训练交叉熵 {l.item():.4f}')
    t1 = time.time(); _, lp = lin_task(('QF', 19, 1000., -1)); W(f'计时：一次五折线性 {time.time()-t1:.1f} 秒；第 19 层 QF 留出交叉熵 {ce_of(lp).mean():.3f}')
    if SMOKE: sys.exit(0)

    CONDS = ['Q', 'F', 'QF', 'QFo', 'O', 'QO', 'C', 'QC']
    args = [(c, L, l2, -1) for c in CONDS for L in LAYERS for l2 in L2S] + [(c, L, l2, s) for c in ['Q', 'QF'] for L in LAYERS for l2 in L2S for s in [0, 1, 2]]
    LIN = pmap(lin_task, args); W(f'线性探针完成 {time.time()-t0:.0f} 秒')
    mean_ce = {l2: np.mean([ce_of(LIN[(c, L, l2, -1)]).mean() for c in CONDS for L in LAYERS]) for l2 in L2S}
    L2 = min(mean_ce, key=mean_ce.get)
    W(f'正则强度（所有真实条件、所有层平均留出交叉熵）：' + '；'.join(f'l2={k:g}: {v:.4f}' for k, v in mean_ce.items()) + f' → 主表用 l2={L2:g}')
    NLR = pmap(mlp_task, [(c, L, -1) for c in ['Q', 'QF', 'QFo', 'QO', 'QC'] for L in NL_LAYERS] + [(c, L, 0) for c in ['Q', 'QF'] for L in NL_LAYERS])
    W(f'小非线性完成 {time.time()-t0:.0f} 秒')
    LC = pmap(lc_task, [(c, L, L2, s) for c in ['Q', 'QF', 'QC'] for L in [15, 19, 23] for s in range(5)])
    OC = pmap(oc_task, [(c, L, L2) for c in ['Q', 'QF', 'QFo', 'QC'] for L in [15, 19, 23]])
    W(f'学习曲线、在线编码完成 {time.time()-t0:.0f} 秒')

    PR = prior_ce(); ceF0, aF0 = softmax_ce(META['lgF']); ceC0, aC0 = softmax_ce(META['lgC']); ceQ0, aQ0 = softmax_ce(META['lgQ'])
    GRPS = [('全记住答错、片段答对', D1), ('两者都对', BR), ('全部', np.ones(N, bool))]
    W('\n## 表 0：模型自己的读出（不训练）与先验，平均交叉熵（nat）/ 答对题数')
    W('| 组 | 题数 | 均匀 | 标签先验 | 只问题 模型输出 | 全记住 模型输出 | 片段 模型输出 |\n|---|---|---|---|---|---|---|')
    for nm, m in GRPS:
        W(f'| {nm} | {m.sum()} | {np.log(4):.3f} | {PR[m].mean():.3f} | {ceQ0[m].mean():.3f} / {int(aQ0[m].sum())} | {ceF0[m].mean():.3f} / {int(aF0[m].sum())} | {ceC0[m].mean():.3f} / {int(aC0[m].sum())} |')
    lensce = lambda L: softmax_ce(META['lensF'][:, L])
    W('\n全记住运行逐层 logit lens（不训练，按模型自己的输出头读）交叉熵 / 答对题数：')
    W('| 组 | ' + ' | '.join(f'第 {L} 层' for L in LAYERS) + ' |\n|---|' + '---|' * len(LAYERS))
    for nm, m in GRPS[:2]: W(f'| {nm} | ' + ' | '.join(f'{lensce(L)[0][m].mean():.2f} / {int(lensce(L)[1][m].sum())}' for L in LAYERS) + ' |')

    NAME = {'Q': '只问题', 'F': '只全记住', 'QF': '问题+全记住', 'QFo': '问题+别的视频的全记住', 'O': '只别的视频片段', 'QO': '问题+别的视频片段', 'C': '只证据片段', 'QC': '问题+证据片段'}
    for nm, m in GRPS:
        W(f'\n## 表 1（{nm}，{m.sum()} 题）：线性探针留出交叉熵（nat）/ 答对题数，l2={L2:g}，五折按视频')
        W('| 条件 | ' + ' | '.join(f'第 {L} 层' for L in LAYERS) + ' |\n|---|' + '---|' * len(LAYERS))
        W(f'| 标签先验 | ' + ' | '.join(f'{PR[m].mean():.3f}' for L in LAYERS) + ' |')
        for c in CONDS:
            W(f'| {NAME[c]} | ' + ' | '.join(f'{ce_of(LIN[(c, L, L2, -1)])[m].mean():.3f} / {int(acc_of(LIN[(c, L, L2, -1)])[m].sum())}' for L in LAYERS) + ' |')
    def shuf_gain(R_, L, l2=None):
        g = []
        for s in [0, 1, 2]:
            ys = shuffle_labels(Y, seed=s)
            if l2 is None: g.append(ce_of(R_[('Q', L, s)], ys) - ce_of(R_[('QF', L, s)], ys))
            else: g.append(ce_of(R_[('Q', L, l2, s)], ys) - ce_of(R_[('QF', L, l2, s)], ys))
        return np.mean(g, 0)
    def comp_table(title, get, layers, shuf):
        for nm, m in GRPS[:2]:
            W(f'\n## {title}（{nm}，{m.sum()} 题）：差值与按视频 bootstrap 95% 区间')
            W('| 层 | 多答对题数：问题+全记住 − 只问题 | 条件信息：只问题 − 问题+全记住 | 内容对照：问题+别的视频全记住 − 问题+全记住 | 问题+别的视频片段 − 问题+全记住 | 离上限：问题+全记住 − 问题+证据片段 | 打乱标签下同一增益（全部题） | 选择性：条件信息 − 打乱标签增益 |\n|---|---|---|---|---|---|---|---|')
            for L in layers:
                q, qf, qfo, qo, qc = [ce_of(get(c, L)) for c in ['Q', 'QF', 'QFo', 'QO', 'QC']]
                sg = shuf(L); sgm = sg.mean()
                W(f'| {L} | {cnt(acc_of(get("QF", L)), acc_of(get("Q", L)), m)} | {ci(q, qf, m)} | {ci(qfo, qf, m)} | {ci(qo, qf, m)} | {ci(qf, qc, m)} | {sgm:+.3f} | {ci(q - sgm, qf, m)} |')
    comp_table(f'表 2 线性探针，l2={L2:g}', lambda c, L: LIN[(c, L, L2, -1)], LAYERS, lambda L: shuf_gain(LIN, L, L2))
    W('\n只给证据片段的上限本身（线性）：只问题 − 问题+证据片段，及 只问题 − 问题+别的视频片段')
    W('| 层 | 组 | 只问题 − 问题+证据片段 | 多答对题数 | 只问题 − 问题+别的视频片段 |\n|---|---|---|---|---|')
    for L in LAYERS:
        for nm, m in GRPS[:2]:
            q, qc, qo = [ce_of(LIN[(c, L, L2, -1)]) for c in ['Q', 'QC', 'QO']]
            W(f'| {L} | {nm} | {ci(q, qc, m)} | {cnt(acc_of(LIN[("QC", L, L2, -1)]), acc_of(LIN[("Q", L, L2, -1)]), m)} | {ci(q, qo, m)} |')
    for nm, m in GRPS[:2]:
        W(f'\n## 表 3 小非线性（{nm}）：留出交叉熵 / 答对题数')
        W('| 条件 | ' + ' | '.join(f'第 {L} 层' for L in NL_LAYERS) + ' |\n|---|' + '---|' * len(NL_LAYERS))
        for c in ['Q', 'QF', 'QFo', 'QO', 'QC']:
            W(f'| {NAME[c]} | ' + ' | '.join(f'{ce_of(NLR[(c, L, -1)])[m].mean():.3f} / {int(acc_of(NLR[(c, L, -1)])[m].sum())}' for L in NL_LAYERS) + ' |')
    def shuf_nl(L):
        ys = shuffle_labels(Y, seed=0); return ce_of(NLR[('Q', L, 0)], ys) - ce_of(NLR[('QF', L, 0)], ys)
    comp_table('表 4 小非线性', lambda c, L: NLR[(c, L, -1)], NL_LAYERS, shuf_nl)
    W(f'\n## 表 5 学习曲线（线性，l2={L2:g}；30% 视频留出，5 次切分平均）：留出交叉熵 全部 / 全记住答错且片段答对')
    sizes = [50, 100, 200, 300, 400]
    W('| 层 | 条件 | ' + ' | '.join(f'{s} 样本' for s in sizes) + ' |\n|---|---|' + '---|' * len(sizes))
    for L in [15, 19, 23]:
        for c in ['Q', 'QF', 'QC']:
            cells = []
            for s in sizes:
                v = [r for sd in range(5) for r in LC[(c, L, L2, sd)] if r[0] == s]
                cells.append(f'{np.mean([r[1] for r in v]):.3f} / {np.nanmean([r[2] for r in v]):.3f}' if v else '—')
            W(f'| {L} | {NAME[c]} | ' + ' | '.join(cells) + ' |')
    W(f'\n## 表 6 在线编码长度（nat，全部 {N} 题；均匀编码 {N*np.log(4):.0f}）')
    W('| 层 | ' + ' | '.join(NAME[c] for c in ['Q', 'QF', 'QFo', 'QC']) + ' |\n|---|---|---|---|---|')
    for L in [15, 19, 23]: W(f'| {L} | ' + ' | '.join(f'{OC[(c, L, L2)]:.0f}' for c in ['Q', 'QF', 'QFo', 'QC']) + ' |')
    W('\n## 表 7 正则强度敏感性（线性，全记住答错且片段答对）：条件信息 只问题 − 问题+全记住')
    W('| 层 | ' + ' | '.join(f'l2={l:g}' for l in L2S) + ' |\n|---|---|---|---|')
    for L in LAYERS: W(f'| {L} | ' + ' | '.join(ci(ce_of(LIN[("Q", L, l, -1)]), ce_of(LIN[("QF", L, l, -1)]), D1) for l in L2S) + ' |')
    W(f'\n总用时 {time.time()-t0:.0f} 秒')
    open(f'{OUT}/summary73.md', 'w').write('\n'.join(LOG) + '\n')
    np.savez_compressed(f'{OUT}/perq73.npz', id=META['id'], run=META['run'], video=G, gt=Y, D1=D1, BR=BR,
                        **{f'lin_{c}_{L}': LIN[(c, L, L2, -1)] for c in CONDS for L in LAYERS}, **{f'nl_{c}_{L}': NLR[(c, L, -1)] for c in ['Q', 'QF', 'QFo', 'QO', 'QC'] for L in NL_LAYERS})

