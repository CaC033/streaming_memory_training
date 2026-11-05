# ovo-76 可用信息探针（诊断用，不作方法训练）：全记住运行 8 个全注意力层的逐头注意力输出里有没有本视频的答案信息
import os, sys, json, csv, time, glob
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[v] = '1'
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
OUT = f'{R}/results/r76'; FULL = [3, 7, 11, 15, 19, 23, 27, 31]; L2S = [1000., 10000., 100000.]
NL_LAYERS = [3, 7, 11, 15, 19, 23]; LC_LAYERS = [11, 15, 19, 23]; NPROC = int(os.environ.get('NPROC', '8')); HG_K = 4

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
# ---------------- 两种读法 ----------------
# 末位 token：每个选项一组权重（= kernel 共享 w 作用在分块特征上，ovo-73 已核对等价）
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
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6; A = (Xtr - mu) / sd; Bm = (Xte - mu) / sd
    U, S, Vt = np.linalg.svd(A, full_matrices=False); k = int((S > S[0] * 1e-6).sum()); V = Vt[:k].T
    return A @ V, Bm @ V
# 选项 token 平均：逐选项特征、共享 w（kernel mc_linear_fit 原函数），投影到训练选项向量张成的空间（精确等价）
def proj_opt(Xtr, Xte):
    n, K, d = Xtr.shape; Ztr, Zte = proj(Xtr.reshape(-1, d), Xte.reshape(-1, d)); r = Ztr.shape[1]
    return Ztr.reshape(n, K, r), Zte.reshape(len(Xte), K, r)
def opt_logp(Z, w):
    s = Z @ w; s = s - s.max(1, keepdims=True); return s - np.log(np.exp(s).sum(1, keepdims=True))
def fold_ids(groups, folds=5, seed=0):
    ug = np.unique(groups); rng = np.random.default_rng(seed); rng.shuffle(ug)
    fo = {g: i % folds for i, g in enumerate(ug)}; return np.array([fo[g] for g in groups])

# ---------------- 数据 ----------------
OLD = {}
def load():
    rows = {}
    for fn in sorted(glob.glob(f'{OUT}/full_p*.jsonl')):
        for l in open(fn): d = json.loads(l); rows[d['id']] = d
    keep = []   # ovo-73 的 622 题（逐题表里有的）
    for run in ['r38', 'r40']:
        for d in csv.DictReader(open(f'{R}/results/{run}/an38_perq.csv')):
            i = int(d['id'])
            if i in rows and os.path.exists(f'{OUT}/npz/{i}.npz'): keep.append((run, i)); OLD[i] = (int(d['F']), int(d['C']))
    ids = [i for _, i in keep]; n = len(ids)
    meta = dict(id=np.array(ids), run=np.array([r for r, _ in keep]), video=np.array([rows[i]['video'] for i in ids]), gt=np.array([rows[i]['gt'] for i in ids]),
                **{f'lg{k}': np.array([rows[i][f'lg{k}'] for i in ids], float) for k in 'FCQ'},
                refdiff=np.array([rows[i].get('ref_maxdiff', np.nan) for i in ids]), cutsok=np.array([rows[i]['cuts_prefix_ok'] for i in ids]))
    # 每头证据注意力份额（全记住运行，问题 token 平均），取自 r38/r40 已存的 attF_mean
    share = np.zeros((n, 8, 16)); shareC = np.zeros((n, 8, 16))
    for j, (run, i) in enumerate(keep):
        z = np.load(f'{R}/results/{run}/npz/{i}_full.npz'); e0, e1 = rows[i]['evk']; k0, k1 = rows[i]['ks']
        a = z['attF_mean'].astype(np.float64); share[j] = a[:, :, e0:e1 + 1].sum(-1)
        c = z['attC_mean'].astype(np.float64); shareC[j] = c[:, :, e0 - k0:e1 - k0 + 1].sum(-1)
    cache = f'{OUT}/feats76_n{n}.npz'
    if os.path.exists(cache) and '--smoke' not in sys.argv:
        z = np.load(cache); feats = {k: z[k].astype(np.float32) for k in z.files}
    else:
        feats = {f'{p}{c}': np.zeros((n, 8, 4096) if p == 'last' else (n, 8, 4, 4096), np.float32) for p in ['last', 'opt'] for c in 'FCQ'}
        for j, i in enumerate(ids):
            z = np.load(f'{OUT}/npz/{i}.npz'); cuts = z['cuts']
            for c in 'FCQ':
                a = z[f'ao{c}'].astype(np.float32); feats[f'last{c}'][j] = a[:, -1]
                for k in range(4): feats[f'opt{c}'][j, :, k] = a[:, cuts[k]:cuts[k + 1]].mean(1)
        if '--smoke' not in sys.argv: np.savez(cache, **{k: v.astype(np.float16) for k, v in feats.items()})
    return meta, feats, share, shareC
META, FEATS, SHARE, SHAREC = load()
N = len(META['gt']); Y = META['gt']; G = META['video']; FID = fold_ids(G)
FR = META['lgF'].argmax(1) == Y; CR = META['lgC'].argmax(1) == Y
D1 = ~FR & CR; BR = FR & CR
rng = np.random.default_rng(7); PERM = np.zeros(N, int)
for i in range(N): PERM[i] = rng.choice(np.where(G != G[i])[0])
MS = SHARE.mean(0); ORD = np.argsort(-MS, 1)   # 每层按全部题平均证据份额从高到低排头
HEADS = {'all': [list(range(16))] * 8, 'high': [sorted(ORD[l, :HG_K].tolist()) for l in range(8)], 'low': [sorted(ORD[l, -HG_K:].tolist()) for l in range(8)]}
def X_of(pos, cond, L, hg):
    li = FULL.index(L); hs = HEADS[hg][li]
    cols = np.concatenate([np.arange(h * 256, (h + 1) * 256) for h in hs])
    f = lambda c: FEATS[f'{pos}{c}'][:, li][..., cols]
    cat = lambda a, b: np.concatenate([a, b], -1)
    return {'Q': lambda: f('Q'), 'F': lambda: f('F'), 'C': lambda: f('C'), 'QF': lambda: cat(f('Q'), f('F')),
            'QFo': lambda: cat(f('Q'), f('F')[PERM]), 'QC': lambda: cat(f('Q'), f('C'))}[cond]()

def lin_task(a):
    pos, cond, L, hg, l2, sh = a; X = X_of(pos, cond, L, hg); y = Y if sh < 0 else shuffle_labels(Y, seed=sh); LP = np.zeros((N, 4))
    for f in range(5):
        tr, te = FID != f, FID == f
        if pos == 'last': Ztr, Zte = proj(X[tr], X[te]); LP[te] = fast_logp(Zte, fast_fit(Ztr, y[tr], l2))
        else: Ztr, Zte = proj_opt(X[tr], X[te]); LP[te] = opt_logp(Zte, mc_linear_fit(Ztr, y[tr], l2))
    return a, LP
def mlp_task(a):
    import torch, torch.nn as nn; torch.set_num_threads(1)
    pos, cond, L, hg, sh = a; X = X_of(pos, cond, L, hg); y = Y if sh < 0 else shuffle_labels(Y, seed=sh); P = np.zeros((N, 4))
    for f in range(5):
        tr = np.where(FID != f)[0]; te = np.where(FID == f)[0]
        vids = np.unique(G[tr]); r = np.random.default_rng(100 + f); r.shuffle(vids); vv = set(vids[:max(1, len(vids) // 5)])
        isv = np.array([g in vv for g in G[tr]]); trn, val = tr[~isv], tr[isv]; rest = np.concatenate([val, te])
        if pos == 'last': Zt, Zr = proj(X[trn], X[rest])
        else: Zt, Zr = proj_opt(X[trn], X[rest])
        sc = np.sqrt(Zt.shape[-1] / X.shape[-1]); Zt = torch.tensor(Zt * sc, dtype=torch.float32); Zr = torch.tensor(Zr * sc, dtype=torch.float32)
        Zv, Ze = Zr[:len(val)], Zr[len(val):]; yt = torch.tensor(y[trn]); yv = torch.tensor(y[val]); acc = np.zeros((len(te), 4))
        for s in range(3):
            torch.manual_seed(s)
            if pos == 'last': m = nn.Sequential(nn.Linear(Zt.shape[-1], 256), nn.GELU(), nn.Linear(256, 4))
            else: m = nn.Sequential(nn.Linear(Zt.shape[-1], 256), nn.GELU(), nn.Linear(256, 1))
            fwd = (lambda z: m(z)) if pos == 'last' else (lambda z: m(z).squeeze(-1))
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01); best, bst, bad = 1e9, None, 0
            for ep in range(50):
                m.train(); perm = torch.randperm(len(yt))
                for b in range(0, len(yt), 32):
                    ix = perm[b:b + 32]; opt.zero_grad(); nn.functional.cross_entropy(fwd(Zt[ix]), yt[ix]).backward(); opt.step()
                m.eval()
                with torch.no_grad(): v = nn.functional.cross_entropy(fwd(Zv), yv).item()
                if v < best - 1e-4: best, bst, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad >= 5: break
            m.load_state_dict(bst)
            with torch.no_grad(): acc += torch.softmax(fwd(Ze), -1).numpy()
        P[te] = acc / 3
    return a, np.log(P + 1e-12)
def lc_task(a):
    pos, cond, L, l2, seed = a; X = X_of(pos, cond, L, 'all'); out = []
    ug = np.unique(G); r = np.random.default_rng(seed); r.shuffle(ug)
    te = np.isin(G, ug[:int(len(ug) * 0.3)]); pool = np.where(~te)[0]; r.shuffle(pool)
    for s in [50, 100, 200, 300, 400]:
        if s > len(pool): break
        tr = pool[:s]
        if pos == 'last': Ztr, Zte = proj(X[tr], X[te]); lp = fast_logp(Zte, fast_fit(Ztr, Y[tr], l2))
        else: Ztr, Zte = proj_opt(X[tr], X[te]); lp = opt_logp(Zte, mc_linear_fit(Ztr, Y[tr], l2))
        ce = -lp[np.arange(te.sum()), Y[te]]; out.append((s, ce.mean(), ce[D1[te]].mean()))
    return a, out
def pmap(fn, args):
    with ProcessPoolExecutor(NPROC) as ex: return dict(ex.map(fn, args, chunksize=1))
def ce_of(LP, y=Y): return -LP[np.arange(N), y]
def acc_of(LP, y=Y): return (LP.argmax(1) == y).astype(float)
def ci(a, b, m):
    d, (lo, hi) = cond_info_ci(a[m], b[m], G[m]); return f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]'
def cnt(a, b, m):
    d, (lo, hi) = cond_info_ci(a[m], b[m], G[m]); n = m.sum(); return f'{d*n:+.0f} [{lo*n:+.0f}, {hi*n:+.0f}]'
LOG = []
def W(s=''):
    print(s, flush=True); LOG.append(s)
if __name__ == '__main__':
    t0 = time.time(); SM = '--smoke' in sys.argv
    W(f'# ovo-76 汇总（脚本输出）\n题数 {N}，视频 {len(np.unique(G))}；全记住答错且片段答对 {D1.sum()}（{len(np.unique(G[D1]))} 个视频），两者都对 {BR.sum()}，其余 {N-D1.sum()-BR.sum()}')
    oF = np.array([OLD[i][0] for i in META['id']]) == 1; oC = np.array([OLD[i][1] for i in META['id']]) == 1; oD1 = ~oF & oC
    W(f'分组与 ovo-73（ovo-38/40 原运行）比：全记住答错且片段答对 本次 {D1.sum()}、原来 {oD1.sum()}、两边都是 {(D1 & oD1).sum()}；全记住对错一致 {int((FR == oF).sum())}/{N}，片段对错一致 {int((CR == oC).sum())}/{N}')
    W(f'检查：重跑 logits 与 ovo-38/40 存盘 logits 最大差 {np.nanmax(META["refdiff"]):.4f}（中位 {np.nanmedian(META["refdiff"]):.4f}；差 >0.01 的题 {int((META["refdiff"] > 0.01).sum())}）；选项 token 切分与后缀前缀一致 {int(META["cutsok"].sum())}/{N}')
    W('每层证据份额最高 / 最低的 4 个头（全记住运行、问题 token 平均、全部题平均）：')
    for li, L in enumerate(FULL):
        W(f'- 第 {L} 层：高 {HEADS["high"][li]}（平均份额 {MS[li, HEADS["high"][li]].mean():.3f}），低 {HEADS["low"][li]}（{MS[li, HEADS["low"][li]].mean():.4f}）；有限记忆答错组 高头份额 全记住 {SHARE[D1][:, li, HEADS["high"][li]].mean():.3f} / 片段 {SHAREC[D1][:, li, HEADS["high"][li]].mean():.3f}；两者都对组 {SHARE[BR][:, li, HEADS["high"][li]].mean():.3f} / {SHAREC[BR][:, li, HEADS["high"][li]].mean():.3f}')
    ix = np.arange(80)
    for pos in ['last', 'opt']:
        X = X_of(pos, 'QF', 19, 'all')[ix]
        if pos == 'last': Zt, _ = proj(X, X[:2]); lp = fast_logp(Zt, fast_fit(Zt, Y[ix], 1e-3, maxiter=2000))
        else: Zt, _ = proj_opt(X, X[:2]); lp = opt_logp(Zt, mc_linear_fit(Zt, Y[ix], 1e-3, maxiter=2000))
        W(f'过拟合检查（第 19 层 {pos}，问题+全记住，80 样本，线性）：训练交叉熵 {-lp[np.arange(80), Y[ix]].mean():.4f}')
    t1 = time.time(); _, lp = lin_task(('opt', 'QF', 19, 'all', 10000., -1)); W(f'计时：一次五折选项 token 线性 {time.time()-t1:.1f} 秒，留出交叉熵 {ce_of(lp).mean():.3f}')
    t1 = time.time(); _, lp = lin_task(('last', 'QF', 19, 'all', 10000., -1)); W(f'计时：一次五折末位 token 线性 {time.time()-t1:.1f} 秒，留出交叉熵 {ce_of(lp).mean():.3f}')
    if SM: sys.exit(0)
    POS = ['last', 'opt']; PN = {'last': '答案后缀末位 token', 'opt': '选项 token 平均（逐选项、共享权重）'}
    CONDS = ['Q', 'F', 'QF', 'QFo', 'C', 'QC']
    A = [(p, c, L, 'all', l2, -1) for p in POS for c in CONDS for L in FULL for l2 in L2S]
    LIN = pmap(lin_task, A); W(f'线性（全部头、正则网格）完成 {time.time()-t0:.0f} 秒')
    L2 = {}
    for p in POS:
        mc = {l2: np.mean([ce_of(LIN[(p, c, L, 'all', l2, -1)]).mean() for c in CONDS for L in FULL]) for l2 in L2S}; L2[p] = min(mc, key=mc.get)
        W(f'正则强度（{PN[p]}，所有条件、所有层平均留出交叉熵）：' + '；'.join(f'l2={k:g}: {v:.4f}' for k, v in mc.items()) + f' → 用 l2={L2[p]:g}')
    A2 = [(p, c, L, 'all', L2[p], s) for p in POS for c in ['Q', 'QF'] for L in FULL for s in [0, 1, 2]]
    A2 += [(p, c, L, hg, L2[p], -1) for p in POS for c in ['Q', 'QF', 'QFo', 'QC'] for L in FULL for hg in ['high', 'low']]
    A2 += [(p, c, L, hg, L2[p], 0) for p in POS for c in ['Q', 'QF'] for L in FULL for hg in ['high', 'low']]
    LIN.update(pmap(lin_task, A2)); W(f'打乱标签、头分组完成 {time.time()-t0:.0f} 秒')
    NLR = pmap(mlp_task, [(p, c, L, 'all', -1) for p in POS for c in ['Q', 'QF', 'QFo', 'QC'] for L in NL_LAYERS] + [(p, c, L, 'all', 0) for p in POS for c in ['Q', 'QF'] for L in NL_LAYERS])
    W(f'小非线性完成 {time.time()-t0:.0f} 秒')
    LC = pmap(lc_task, [(p, c, L, L2[p], s) for p in POS for c in ['Q', 'QF', 'QC'] for L in LC_LAYERS for s in range(5)])
    W(f'学习曲线完成 {time.time()-t0:.0f} 秒')

    GR = [('全记住答错、片段答对', D1), ('两者都对', BR)]
    NAME = {'Q': '只问题', 'F': '只全记住', 'QF': '问题+全记住', 'QFo': '问题+别的视频题的全记住', 'C': '只证据片段', 'QC': '问题+证据片段'}
    def sg(R_, p, L, hg, l2, seeds):
        out = []
        for s in seeds:
            ys = shuffle_labels(Y, seed=s); k = (lambda c: (p, c, L, hg, l2, s)) if l2 is not None else (lambda c: (p, c, L, hg, s))
            out.append(ce_of(R_[k('Q')], ys) - ce_of(R_[k('QF')], ys))
        return float(np.mean(out))
    def comp(title, get, layers, shuf):
        for nm, m in GR:
            W(f'\n## {title}（{nm}，{m.sum()} 题）：差值与按视频 bootstrap 95% 区间')
            W('| 层 | 只问题 / 问题+全记住 / 问题+证据片段（留出交叉熵，答对题数） | 多答对题数：问题+全记住 − 只问题 | 条件信息：只问题 − 问题+全记住 | 内容对照：别的视频题全记住 − 本题全记住 | 离上限：问题+全记住 − 问题+证据片段 | 打乱标签增益（全部题） | 选择性 |\n|---|---|---|---|---|---|---|---|')
            for L in layers:
                lp = {c: get(c, L) for c in ['Q', 'QF', 'QFo', 'QC']}; q, qf, qfo, qc = [ce_of(lp[c]) for c in ['Q', 'QF', 'QFo', 'QC']]; s = shuf(L)
                cell = ' / '.join(f'{ce_of(lp[c])[m].mean():.3f}, {int(acc_of(lp[c])[m].sum())}' for c in ['Q', 'QF', 'QC'])
                W(f'| {L} | {cell} | {cnt(acc_of(lp["QF"]), acc_of(lp["Q"]), m)} | {ci(q, qf, m)} | {ci(qfo, qf, m)} | {ci(qf, qc, m)} | {s:+.3f} | {ci(q - s, qf, m)} |')
    for p in POS:
        comp(f'表 A 线性，{PN[p]}，全部 16 头，l2={L2[p]:g}', lambda c, L: LIN[(p, c, L, 'all', L2[p], -1)], FULL, lambda L: sg(LIN, p, L, 'all', L2[p], [0, 1, 2]))
        for hg, hn in [('high', '证据份额最高的 4 头'), ('low', '证据份额最低的 4 头')]:
            comp(f'表 B 线性，{PN[p]}，{hn}', lambda c, L: LIN[(p, c, L, hg, L2[p], -1)], FULL, lambda L: sg(LIN, p, L, hg, L2[p], [0]))
        comp(f'表 C 小非线性，{PN[p]}，全部 16 头', lambda c, L: NLR[(p, c, L, 'all', -1)], NL_LAYERS, lambda L: sg(NLR, p, L, 'all', None, [0]))
    for p in POS:
        W(f'\n## 表 D 只全记住 / 只证据片段 单独（线性，{PN[p]}，全部 16 头）：留出交叉熵，答对题数')
        W('| 组 | 条件 | ' + ' | '.join(f'第 {L} 层' for L in FULL) + ' |\n|---|---|' + '---|' * len(FULL))
        for nm, m in GR:
            for c in ['F', 'C']: W(f'| {nm} | {NAME[c]} | ' + ' | '.join(f'{ce_of(LIN[(p, c, L, "all", L2[p], -1)])[m].mean():.3f}, {int(acc_of(LIN[(p, c, L, "all", L2[p], -1)])[m].sum())}' for L in FULL) + ' |')
        W(f'\n## 表 E 学习曲线（线性，{PN[p]}，l2={L2[p]:g}；30% 视频留出，5 次切分平均）：留出交叉熵 全部 / 全记住答错且片段答对')
        sizes = [50, 100, 200, 300, 400]
        W('| 层 | 条件 | ' + ' | '.join(f'{s} 样本' for s in sizes) + ' |\n|---|---|' + '---|' * len(sizes))
        for L in LC_LAYERS:
            for c in ['Q', 'QF', 'QC']:
                cells = []
                for s in sizes:
                    v = [r for sd in range(5) for r in LC[(p, c, L, L2[p], sd)] if r[0] == s]
                    cells.append(f'{np.mean([r[1] for r in v]):.3f} / {np.nanmean([r[2] for r in v]):.3f}' if v else '—')
                W(f'| {L} | {NAME[c]} | ' + ' | '.join(cells) + ' |')
    for p in POS:
        W(f'\n## 表 F 正则强度敏感性（线性，{PN[p]}，全部头，全记住答错且片段答对）：条件信息 只问题 − 问题+全记住')
        W('| 层 | ' + ' | '.join(f'l2={l:g}' for l in L2S) + ' |\n|---|---|---|---|')
        for L in FULL: W(f'| {L} | ' + ' | '.join(ci(ce_of(LIN[(p, "Q", L, "all", l, -1)]), ce_of(LIN[(p, "QF", L, "all", l, -1)]), D1) for l in L2S) + ' |')
    W(f'\n总用时 {time.time()-t0:.0f} 秒')
    open(f'{OUT}/summary76_n{N}.md', 'w').write('\n'.join(LOG) + '\n')
    np.savez_compressed(f'{OUT}/perq76_n{N}.npz', id=META['id'], video=G, gt=Y, D1=D1, BR=BR, **{f'lin_{p}_{c}_{L}': LIN[(p, c, L, 'all', L2[p], -1)] for p in POS for c in CONDS for L in FULL})

