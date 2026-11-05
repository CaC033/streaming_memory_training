"""ovo-72 诊断用可用信息探针（不作方法训练）：问题末 token 读存储的注意力份额能否提前看出“这题会被带偏”。
总体：细节库 A（S1）答对的题；Y=1 表示每头各自挑（S3）答错。X=S3 下 8 层×16 头的旧存储份额与最近窗口份额（不用证据份额）。
按视频 5 折交叉验证，重复 5 次分折取平均；按视频 bootstrap 95% 区间。CPU only."""
import json, glob, sys, time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import rankdata
def roc_auc_score(y, p):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
from sklearn.preprocessing import StandardScaler
t0 = time.time()
LAY = ['3', '7', '11', '15', '19', '23', '27', '31']
C_LIN = 0.1; NREP = 5; FOLDS = 5; NB = 2000
HGB = dict(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=20, l2_regularization=1.0)
EPS = 1e-6

def shfeat(sh):
    out = []
    for L in LAY:
        a = np.asarray(sh[L], float); assert a.shape == (3, 16), a.shape
        out.append(a[1]); out.append(a[2])          # 旧存储份额, 最近窗口份额（不取 a[0] 证据份额）
    return np.concatenate(out)                     # 256

def load(run, k3, k1):
    rows = []
    for f in sorted(glob.glob(f'results/{run}/v/*.jsonl')):
        for l in open(f):
            d = json.loads(l)
            if d.get('kind') != 'q': continue
            rows.append(dict(id=d['id'], video=d['video'], task=d['task'], x3=shfeat(d['R'][k3]['sh']), x1=shfeat(d['R'][k1]['sh'])))
    return pd.DataFrame(rows)

# ---------- kernel 函数的二分类版本 ----------
def make_model(kind, C=C_LIN):
    if kind == 'lin': return LogisticRegression(C=C, max_iter=5000)
    return HistGradientBoostingClassifier(random_state=0, **HGB)

def fit_pred(kind, Xtr, ytr, Xte, C=C_LIN):
    if Xtr is None:                                 # 空输入：训练折的标签先验
        return np.full(len(Xte) if Xte is not None else 0, ytr.mean())
    if kind == 'lin':
        sc = StandardScaler().fit(Xtr); m = make_model('lin', C).fit(sc.transform(Xtr), ytr)
        return m.predict_proba(sc.transform(Xte))[:, 1]
    m = make_model('hgb').fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]

def ce_of(p, y):
    p = np.clip(p, EPS, 1 - EPS); return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def T_(msg): print(f'[{time.time()-t0:.0f}s] {msg}', flush=True)

def heldout(kind, X, y, g, C=C_LIN):
    """按视频 K 折，重复 NREP 次分折；返回每题平均留出交叉熵与平均预测概率。X=None 为空输入。"""
    ug = np.unique(g); CE = np.zeros(len(y)); P = np.zeros(len(y))
    for r in range(NREP):
        rng = np.random.default_rng(r); u = ug.copy(); rng.shuffle(u)
        fo = {v: i % FOLDS for i, v in enumerate(u)}; fid = np.array([fo[v] for v in g])
        for f in range(FOLDS):
            tr, te = fid != f, fid == f
            if X is None: p = np.full(te.sum(), y[tr].mean())
            else: p = fit_pred(kind, X[tr], y[tr], X[te], C)
            CE[te] += ce_of(p, y[te]) / NREP; P[te] += p / NREP
    return CE, P

def vid_boot(g, B=NB, seed=0):
    ug = np.unique(g); idx = {v: np.where(g == v)[0] for v in ug}; rng = np.random.default_rng(seed)
    for _ in range(B):
        yield np.concatenate([idx[v] for v in rng.choice(ug, len(ug))])

def ci_mean(d, g):
    bs = [d[i].mean() for i in vid_boot(g)]; return d.mean(), np.percentile(bs, [2.5, 97.5])

def auc_ci(p, y, g, pb=None):
    """AUC 及按视频 bootstrap 区间；给 pb 时同时返回 AUC(p)−AUC(pb) 的区间。"""
    a = roc_auc_score(y, p); bs = []; bd = []
    for i in vid_boot(g, seed=1):
        if y[i].min() == y[i].max(): continue
        bs.append(roc_auc_score(y[i], p[i]))
        if pb is not None: bd.append(bs[-1] - roc_auc_score(y[i], pb[i]))
    out = (a, np.percentile(bs, [2.5, 97.5]))
    if pb is not None: out += (a - roc_auc_score(y, pb), np.percentile(bd, [2.5, 97.5]))
    return out

def fmt(m, ci, k=3): return f"{m:+.{k}f} [{ci[0]:+.{k}f}, {ci[1]:+.{k}f}]"

def prequential(kind, X, y, g, fr=(0.05, 0.1, 0.2, 0.4, 0.7, 1.0), seed=0):
    """在线编码长度（nat）：前若干视频训练、编码下一块；第一块按 ln2/题。X=None 为标签先验。"""
    ug = np.unique(g); rng = np.random.default_rng(seed); rng.shuffle(ug)
    order = np.concatenate([np.where(g == v)[0] for v in ug]); cuts = [max(1, int(f * len(order))) for f in fr]
    tot = cuts[0] * np.log(2)
    for a, b in zip(cuts[:-1], cuts[1:]):
        tr, te = order[:a], order[a:b]
        if X is None: p = np.full(len(te), (y[tr].sum() + 0.5) / (len(tr) + 1))
        elif y[tr].min() == y[tr].max(): p = np.full(len(te), (y[tr].sum() + 0.5) / (len(tr) + 1))
        else: p = fit_pred(kind, X[tr], y[tr], X[te])
        tot += ce_of(p, y[te]).sum()
    return tot

def run(tag, df, perq, c1, c3, full=True):
    print(f"\n==================== {tag} ====================")
    m = df.merge(perq[['id', c1, c3, 'grp']], on='id', how='inner'); print('题数（合并后）', len(m))
    # 同视频另一题的 X（在全部题里挑，固定种子）
    rng = np.random.default_rng(7); other = np.zeros(len(m), int)
    for v, ix in m.groupby('video').indices.items():
        for i in ix:
            cand = ix[ix != i]; other[i] = rng.choice(cand)
    X3all = np.stack(m.x3.values); X1all = np.stack(m.x1.values); X3oth = X3all[other]
    pop = (m[c1].values == 1); s = m[pop].reset_index(drop=True)
    y = (s[c3].values == 0).astype(int); g = s.video.values; grp = s.grp.values
    print(f'总体：细节库 A 答对 {pop.sum()} 题，{len(np.unique(g))} 个视频；被带偏（每头各自挑答错）{y.sum()} 题，比例 {y.mean():.3f}')
    for gname in ['right', 'reverse', 'strict_lost', 'other', 'wide_only']:
        k = grp == gname; print(f'  分组 {gname}: n={k.sum()} 被带偏 {y[k].sum()}')
    T = pd.get_dummies(s.task).values.astype(float); print('题型', sorted(s.task.unique()))
    X3 = X3all[pop]; X1 = X1all[pop]; Xo = X3oth[pop]
    lm = lambda X: X.reshape(len(X), 16, 16).mean(2)    # 每层每类（旧/最近）16 头平均 -> 16 维
    conds = {
        '空输入（标签先验）': None,
        '只题型': T,
        '只 X（S3 旧存储+最近窗口份额，256 维）': X3,
        '题型 + X': np.hstack([T, X3]),
        '题型 + X + (X − S1 同特征)': np.hstack([T, X3, X3 - X1]),
        '题型 + 同视频另一题的 X': np.hstack([T, Xo]),
        '题型 + X 每层头平均（16 维）': np.hstack([T, lm(X3)]),
    }
    # ---- 第 3 步：过拟合小样本（40 正 + 40 负） ----
    r = np.random.default_rng(0); pi = np.where(y == 1)[0]; ni = np.where(y == 0)[0]
    sm = np.concatenate([r.choice(pi, 40, replace=False), r.choice(ni, 40, replace=False)])
    Xs = np.hstack([T, X3])[sm]; ys = y[sm]
    sc = StandardScaler().fit(Xs); lr = LogisticRegression(C=1e4, max_iter=20000).fit(sc.transform(Xs), ys)
    print(f'过拟合检查（80 题，题型+X）：线性 C=1e4 训练交叉熵 {ce_of(lr.predict_proba(sc.transform(Xs))[:,1], ys).mean():.4f} nat；',
          end='')
    hg = HistGradientBoostingClassifier(max_depth=None, max_iter=500, min_samples_leaf=2, learning_rate=0.2, l2_regularization=0.0, random_state=0).fit(Xs, ys)
    print(f'梯度提升（放开） {ce_of(hg.predict_proba(Xs)[:,1], ys).mean():.4f} nat；起点 ln2={np.log(2):.4f}')
    # ---- 第 2/4 步：主表 ----
    res = {}
    for kind in ['lin', 'hgb']:
        for name, X in conds.items():
            if X is None and kind == 'hgb': res[(kind, name)] = res[('lin', name)]; continue
            res[(kind, name)] = heldout(kind, X, y, g); T_(f'{kind} {name}')
    # 打乱标签：5 次全局打乱，增益 = CE(题型) − CE(题型+X)
    shuf = {}; shauc = {}
    for kind in ['lin', 'hgb']:
        gains = []
        for sd in range(5):
            ysh = np.random.default_rng(100 + sd).permutation(y)
            a, _ = heldout(kind, T, ysh, g); b, pb = heldout(kind, np.hstack([T, X3]), ysh, g); gains.append(a - b)
            shauc.setdefault(kind, []).append(roc_auc_score(ysh, pb)); T_(f'shuffle {kind} {sd}')
        shuf[kind] = np.mean(gains, 0); T_(f'shuffle {kind}')
    base_name = '只题型'
    for kind, kname in [('lin', '线性（逻辑回归 C=0.1）'), ('hgb', '小非线性（梯度提升 深度3 150轮）')]:
        print(f'\n--- {kname} ---  每题留出交叉熵 nat；条件信息 = CE(只题型) − CE(该条件)，正=多出的信息')
        print('| 条件 | 留出交叉熵 | 比只题型少的交叉熵 [95%] | AUC [95%] | AUC − 只题型 AUC [95%] |')
        print('|---|---|---|---|---|')
        ceB, pB = res[(kind, base_name)]
        for name in conds:
            ce, p = res[(kind, name)]
            a = auc_ci(p, y, g, pB) if name != '空输入（标签先验）' else (0.5, [0.5, 0.5], np.nan, [np.nan, np.nan])
            dI = ci_mean(ceB - ce, g)
            ad = '—' if name in (base_name, '空输入（标签先验）') else fmt(a[2], a[3])
            print(f'| {name} | {ce.mean():.4f} | {fmt(*dI, 4)} | {a[0]:.3f} [{a[1][0]:.3f}, {a[1][1]:.3f}] | {ad} |')
        # 对照
        ceX, _ = res[(kind, '题型 + X')]; ceO, _ = res[(kind, '题型 + 同视频另一题的 X')]
        print(f'内容对照：CE(题型+同视频另一题X) − CE(题型+X) = {fmt(*ci_mean(ceO - ceX, g), 4)}')
        real = ceB - ceX
        print(f'打乱标签（5 次平均）：题型+X 留出 AUC {np.mean(shauc[kind]):.3f}（5 次 {min(shauc[kind]):.3f}–{max(shauc[kind]):.3f}）；题型+X 比只题型少的交叉熵 = {fmt(*ci_mean(shuf[kind], g), 4)}；选择性（真实 − 打乱）= {fmt(*ci_mean(real - shuf[kind], g), 4)}')
        # 子集
        for gname, lab in [('right', '两者都对（ovo-54 分组：细节库 A 与全 KV 都对）'), ('reverse', '细节库 A 对、全 KV 错')]:
            k = grp == gname; yk = y[k]; gk = g[k]
            _, pX = res[(kind, '题型 + X')]
            line = f'子集 {lab}: n={k.sum()} 被带偏 {yk.sum()}；题型+X 比只题型少的交叉熵 {fmt(*ci_mean(real[k], gk), 4)}'
            if yk.min() != yk.max():
                a = auc_ci(pX[k], yk, gk, pB[k]); line += f'；AUC 题型+X {a[0]:.3f} [{a[1][0]:.3f}, {a[1][1]:.3f}]，减只题型 {fmt(a[2], a[3])}'
            print(line)
    print('\n--- 线性正则敏感性（同一折，主表用 C=0.1）：比只题型少的交叉熵 [95%] / AUC ---')
    for Cs in [0.01, 0.001]:
        ceB, pB = heldout('lin', T, y, g, Cs); line = f'C={Cs}: 只题型 CE {ceB.mean():.4f} AUC {roc_auc_score(y, pB):.3f}'
        for nm in ['题型 + X', '题型 + 同视频另一题的 X', '题型 + X 每层头平均（16 维）']:
            ce, p = heldout('lin', conds[nm], y, g, Cs); line += f'；{nm} {fmt(*ci_mean(ceB - ce, g), 4)} / AUC {roc_auc_score(y, p):.3f}'
        print(line); T_(f'sens C={Cs}')
    if not full: return
    # ---- 学习曲线：30% 视频留出，5 次随机切分平均 ----
    print('\n--- 学习曲线（30% 视频留出，5 次切分平均；数=只题型 CE − 题型+X CE，nat） ---')
    ug = np.unique(g); sizes = [100, 200, 400, 10**9]; XB = np.hstack([T, X3]); tab = {}
    for sp in range(5):
        rr = np.random.default_rng(50 + sp); u = ug.copy(); rr.shuffle(u); te = np.isin(g, u[:int(0.3 * len(u))])
        pool = np.where(~te)[0]; rr.shuffle(pool)
        for sz in sizes:
            tr = pool[:min(sz, len(pool))]
            for kind in ['lin', 'hgb']:
                d = ce_of(fit_pred(kind, T[tr], y[tr], T[te]), y[te]).mean() - ce_of(fit_pred(kind, XB[tr], y[tr], XB[te]), y[te]).mean()
                tab.setdefault((kind, min(sz, len(pool)) if sz < 10**9 else '全部'), []).append(d)
    print('| 训练题数 | 线性 | 梯度提升 |'); print('|---|---|---|')
    for sz in [100, 200, 400, '全部']:
        kl = [k for k in tab if k[0] == 'lin' and k[1] == sz]
        if not kl: continue
        print(f"| {sz} | {np.mean(tab[('lin', sz)]):+.4f} | {np.mean(tab[('hgb', sz)]):+.4f} |")
    print('（“全部”≈ 70% 视频的题数：', int(len(y) * 0.7), '左右）')
    # ---- 在线编码长度 ----
    print('\n--- 在线编码长度（nat，越短越好学；n·ln2 =', f'{len(y) * np.log(2):.1f}）---')
    for kind in ['lin', 'hgb']:
        L0 = prequential(kind, None, y, g); LT = prequential(kind, T, y, g); LX = prequential(kind, np.hstack([T, X3]), y, g)
        print(f'{kind}: 标签先验 {L0:.1f}；只题型 {LT:.1f}；题型+X {LX:.1f}；题型+X 比只题型短 {LT - LX:+.1f}')
    return dict(y=y, ids=s.id.values)

WHICH = sys.argv[1]
if WHICH == 'r66':
    perq66 = pd.read_csv('results/r66/an66_perq.csv'); df66 = load('r66', 'S3', 'S1'); T_('loaded r66')
    run('ovo-66 全集（主）', df66, perq66, 'c_S1', 'c_S3', full=True)
    # 标签可重复性：两作业细节库 A 都答对的题，“被带偏”是否一致（只用 perq 表）
    p67 = pd.read_csv('results/r67/an67_perq.csv')
    a = perq66[['id', 'c_S1', 'c_S3']].merge(p67[['id', 'c_S1_R0', 'c_S3_R0']], on='id')
    a = a[(a.c_S1 == 1) & (a.c_S1_R0 == 1)]
    print('\n标签可重复性（ovo-66 与 ovo-67 R0 中细节库 A 都答对的题）n=', len(a), '；行=ovo-66 被带偏，列=ovo-67 被带偏：')
    print(pd.crosstab(1 - a.c_S3, 1 - a.c_S3_R0).to_string())
else:
    perq67 = pd.read_csv('results/r67/an67_perq.csv'); df67 = load('r67', 'S3_R0', 'S1_R0'); T_('loaded r67')
    run('ovo-67 原样读法 R0（复现，同设置另一作业）', df67, perq67, 'c_S1_R0', 'c_S3_R0', full=False)
print(f'\n用时 {time.time() - t0:.0f} 秒')

