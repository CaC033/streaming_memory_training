"""ovo-87 analysis: tables for (1) content preservation, (2) stream perturbation, (3) read-time localisation, (4) answer-state probes.
Reads results/r87/v/<video>.npz (one per video). Probes: usable-information-probe kernel (probe_kernel.py), leave-one-video-out."""
import json, glob, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_kernel import heldout_ce, cond_info_ci, shuffle_labels
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
D = sys.argv[1] if len(sys.argv) > 1 else f'{B}/results/r87/v'; OUT = sys.argv[2] if len(sys.argv) > 2 else f'{B}/results/r87'
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']
Z = {os.path.basename(f)[:-4]: dict(np.load(f, allow_pickle=False)) for f in sorted(glob.glob(f'{D}/*.npz'))}
FULL = [3, 7, 11, 15, 19, 23, 27, 31]; HSEL = list(range(0, 33, 4)); HL = [11, 15, 19, 23, 27]
L = []; P = lambda s='': L.append(s)
vids = sorted(Z); P(f'视频 {len(vids)}：' + '，'.join(f"{v}（{int(Z[v]['nC'])} 秒，{len(Z[v]['qids'])} 题）" for v in vids))
for v in vids: P(f'- {v} 冒烟/一致性：{Z[v]["smoke_checks"]}；GPU {Z[v]["gpu"]}')
# ---------------- (0) answers
P(); P('## 本批题的答对数'); P()
gt = np.concatenate([Z[v]['gt'] for v in vids]); grp = np.concatenate([[k] * len(Z[v]['qids']) for k, v in enumerate(vids)])
for c in ('c0', 'c1', 'c4'):
    lg = np.concatenate([Z[v][f'{c}_lg'] for v in vids]); P(f'- {c}：{int((lg.argmax(1) == gt).sum())} / {len(gt)}')
# ---------------- (1) content preservation
P(); P('## (1) 内容保留：流里的 8 个软 token 与单独上下文（开头 + 软 token）的余弦（段平均、token 平均）'); P()
P('| 条件 | 段数 | ' + ' | '.join(f'隐藏 第{l}层' for l in HSEL) + ' |'); P('|' + '---|' * (len(HSEL) + 2))
for c in ('c1', 'c4'):
    H = np.concatenate([Z[v][f'{c}_seg_hcos'].astype(np.float32) for v in vids])     # (nseg, 33, 8)
    P(f'| {c} | {H.shape[0]} | ' + ' | '.join(f'{H[:, l].mean():.3f}' for l in HSEL) + ' |')
P(); P('| 条件 | ' + ' | '.join(f'第{l}层 K / V' for l in FULL) + ' |'); P('|' + '---|' * (len(FULL) + 1))
for c in ('c1', 'c4'):
    K = np.concatenate([Z[v][f'{c}_seg_kcos'].astype(np.float32) for v in vids]); V = np.concatenate([Z[v][f'{c}_seg_vcos'].astype(np.float32) for v in vids])
    P(f'| {c} | ' + ' | '.join(f'{K[:, j].mean():.3f} / {V[:, j].mean():.3f}' for j in range(8)) + ' |')
def nn_id(Qs, Ci, Co, ido, idq=None):
    """Qs (n,d) in-stream; Ci (n,d) isolated reps of the inserted tiles (same order); Co (m,d) isolated reps of the other video's tiles.
    ido: tile ids of the inserted tiles (duplicates count as own). Returns shares: own / same-video other / other video."""
    q = Qs / np.linalg.norm(Qs, axis=1, keepdims=True); A = np.concatenate([Ci, Co]); A = A / np.linalg.norm(A, axis=1, keepdims=True)
    nn_ = (q @ A.T).argmax(1); n = len(Qs); own = np.array([nn_[t] < n and ido[nn_[t]] == ido[t] for t in range(n)]); same = (nn_ < n) & ~own
    return own.mean(), same.mean(), (nn_ >= n).mean(), np.mean([(ido == ido[t]).sum() / (n + len(Co)) for t in range(n)])
def tile_ids(v, c):
    n = len(Z[v][f'{c}_seg_k'])
    if c == 'c1': return np.arange(n)
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; nu = len(np.load(f'{B}/results/r83/v/{u}.npz')['tiles']); return np.arange(n) % nu
P(); P('段识别（最近邻，余弦）：流里的段表示找候选里最像的一个。候选 = 插入的这些段的单独表示 + 另一组段的单独表示（c1 的另一组是别的视频的段，c4 的另一组是本视频的段）。命中本段 / 本组其他段 / 另一组；随机命中本段约 1/候选数。'); P()
P('| 条件 | 表示 | 命中本段 | 本组其他段 | 另一组 | 随机命中本段 |'); P('|---|---|---|---|---|---|')
for c, o in (('c1', 'c4'), ('c4', 'c1')):
    for li_, l in enumerate(HSEL):
        r = np.array([nn_id(Z[v][f'{c}_seg_h_s'][:, li_].astype(np.float32), Z[v][f'{c}_seg_h_i'][:, li_].astype(np.float32), Z[v][f'{o}_seg_h_i'][:, li_].astype(np.float32), tile_ids(v, c)) for v in vids])
        P(f'| {c} | 隐藏 第{l}层 | {r[:, 0].mean():.3f} | {r[:, 1].mean():.3f} | {r[:, 2].mean():.3f} | {r[:, 3].mean():.4f} |')
    for j, l in enumerate(FULL):
        for kk, nm in ((0, 'K'), (1, 'V')):
            r = np.array([nn_id(Z[v][f'{c}_seg_kv_s'][:, j, kk].astype(np.float32), Z[v][f'{c}_seg_kv_i'][:, j, kk].astype(np.float32), Z[v][f'{o}_seg_kv_i'][:, j, kk].astype(np.float32), tile_ids(v, c)) for v in vids])
            P(f'| {c} | {nm} 第{l}层 | {r[:, 0].mean():.3f} | {r[:, 1].mean():.3f} | {r[:, 2].mean():.3f} | {r[:, 3].mean():.4f} |')
# ---------------- (2) stream perturbation
P(); P('## (2) 流扰动：之后画面写下的 K / V 与无段时（c0）的差 1 − 余弦，按距上次插段的秒数分箱（K 已对齐位置平移）'); P()
BINS = [(-1, 0, '首次插段之前'), (1, 1, '1 秒'), (2, 3, '2–3 秒'), (4, 9, '4–9 秒'), (10, 19, '10–19 秒'), (20, 31, '20–30 秒')]
def dist(v):
    nC = int(Z[v]['nC']); b = np.sort(Z[v]['bounds']); d = np.full(nC, -1)
    for k in range(nC):
        prev = b[b < k]; d[k] = (k - prev.max()) if len(prev) else -1
    return d
P('| 条件 | 距插段 | 秒数 | ' + ' | '.join(f'第{l}层 K / V' for l in FULL) + ' |'); P('|' + '---|' * (len(FULL) + 3))
DR = {}
for c in ('c1', 'c4'):
    for lo, hi, nm in BINS:
        ks, vs = [], []
        for v in vids:
            d = dist(v); m = (d >= lo) & (d <= hi) if lo >= 0 else d < 0; ks.append(Z[v][f'{c}_kcos'][m]); vs.append(Z[v][f'{c}_vcos'][m])
        K = 1 - np.concatenate(ks); V = 1 - np.concatenate(vs); DR[(c, nm)] = (K, V)
        P(f'| {c} | {nm} | {K.shape[0]} | ' + ' | '.join(f'{np.nanmean(K[:, j]):.4f} / {np.nanmean(V[:, j]):.4f}' for j in range(8)) + ' |')
Kc1 = np.concatenate([1 - Z[v]['c1_kcos'] for v in vids]); Kc4 = np.concatenate([1 - Z[v]['c4_kcos'] for v in vids]); ok = ~np.isnan(Kc1[:, 0]) & ~np.isnan(Kc4[:, 0])
P(); P('c1 与 c4 的漂移逐秒是否一样：' + '；'.join(f'第{l}层 相关 {np.corrcoef(Kc1[ok, j], Kc4[ok, j])[0, 1]:.3f}、c1/c4 比 {np.nanmean(Kc1[ok, j]) / max(1e-9, np.nanmean(Kc4[ok, j])):.3f}' for j, l in enumerate(FULL)))
P(); P('DeltaNet 状态在 30 秒边界的相对差（与 c0 比；24 个线性层平均，以及最小/最大层），按边界序号分段'); P()
P('| 条件 | 边界段 | 边界数 | 层平均 | 最小层 | 最大层 |'); P('|---|---|---|---|---|---|')
for c in ('c1', 'c4'):
    A = [Z[v][f'{c}_dn'] for v in vids]
    for nm, sl in (('第 1–5 个', slice(0, 5)), ('第 6–20 个', slice(5, 20)), ('第 21 个以后', slice(20, None))):
        X = np.concatenate([a[sl] for a in A if len(a[sl])]); m = X.mean(0)
        P(f'| {c} | {nm} | {X.shape[0]} | {X.mean():.4f} | {m.min():.4f} | {m.max():.4f} |')
X1 = np.concatenate([Z[v]['c1_dn'] for v in vids]); X4 = np.concatenate([Z[v]['c4_dn'] for v in vids])
P(f'- 逐边界逐层 c1 与 c4 相对差的相关 {np.corrcoef(X1.ravel(), X4.ravel())[0, 1]:.3f}；c1/c4 平均比 {X1.mean() / X4.mean():.3f}')
# ---------------- (3) read-time localisation
P(); P('## (3) 答题时定位：最后一个问题 token 在段区各段组上的注意力（头平均）。证据组 = 含证据段的组；c4 用同一时刻的那几组。随机 = 每题随机抽同样数目的组。'); P()
P('| 条件 | 层 | 段区总份额 | 证据组占段区 | 随机组占段区 | 证据组名次百分位（0 = 最高） | 证据组排第 1 的题比例 | 随机组排第 1 |'); P('|---|---|---|---|---|---|---|---|')
rng = np.random.default_rng(87)
for c in ('c1', 'c4'):
    for j, l in enumerate(FULL):
        tot, evs, rs, rk, top, rtop = [], [], [], [], [], []
        for v in vids:
            Zv = Z[v]; T = Zv['tiles']; cnt = Zv[f'{c}_counts']; cum = np.concatenate([[0], np.cumsum(cnt)]); G = len(cnt)
            if G == 0 or cnt.sum() == 0: continue
            sh = Zv[f'{c}_sh'][:, j]
            for qi in range(len(Zv['qids'])):
                a_, b_ = Zv['ev'][qi]; evt = [t for t, (x, y) in enumerate(T) if x < b_ + 1e-6 and y > a_]
                evg = sorted({int(np.searchsorted(cum, t, side='right') - 1) for t in evt if t < cum[-1]})
                gm = Zv[f'{c}_gm'][qi, j, :G]; s_ = gm.sum()
                if not evg or s_ <= 0: continue
                rg = rng.choice(G, len(evg), replace=False); order = (-gm).argsort(); pos = np.empty(G); pos[order] = np.arange(G)
                tot.append(sh[qi][3]); evs.append(gm[evg].sum() / s_); rs.append(gm[rg].sum() / s_)
                rk.append(pos[evg].min() / max(1, G - 1)); top.append(pos[evg].min() == 0); rtop.append(pos[rg].min() == 0)
        P(f'| {c} | 第{l}层 | {np.mean(tot):.4f} | {np.mean(evs):.3f} | {np.mean(rs):.3f} | {np.mean(rk):.3f} | {np.mean(top):.3f} | {np.mean(rtop):.3f} |')
# ---------------- (4) answer-state probes
P(); P('## (4) 答题位置信息：线性多选探针（选项 token 平均状态作每个选项的特征；按视频留一交叉验证；l2=10），留出交叉熵（奈特，越低越好），随机 = ln 4 = 1.386'); P()
P('| 特征 | c0 | c1 | c4 | c1 − c0 信息（区间） | c4 − c0 | c1 − c4 | 打乱标签 c1 |'); P('|---|---|---|---|---|---|---|---|')
for hl_i, l in enumerate(HL):
    X = {c: np.concatenate([Z[v][f'{c}_opt'][:, hl_i].astype(np.float32) for v in vids]) for c in ('c0', 'c1', 'c4')}
    ce = {c: heldout_ce(X[c], gt, grp, folds=len(vids), l2=10.0) for c in X}
    def ci(a, b):
        e, (lo, hi) = cond_info_ci(ce[a], ce[b], grp); return f'{e:+.3f} [{lo:+.3f}, {hi:+.3f}]'
    ys = shuffle_labels(gt, seed=87); ces = heldout_ce(X['c1'], ys, grp, folds=len(vids), l2=10.0)
    P(f'| 选项 token 第{l}层 | {ce["c0"].mean():.3f} | {ce["c1"].mean():.3f} | {ce["c4"].mean():.3f} | {ci("c0", "c1")} | {ci("c0", "c4")} | {ci("c4", "c1")} | {ces.mean():.3f} |')
P(); P('模型自己的答案分数（各层不训练）的交叉熵：' + '；'.join(f"{c} {np.mean([-(Z[v][f'{c}_lg'][i] - np.logaddexp.reduce(Z[v][f'{c}_lg'][i]))[Z[v]['gt'][i]] for v in vids for i in range(len(Z[v]['qids']))]):.3f}" for c in ('c0', 'c1', 'c4')))
os.makedirs(OUT, exist_ok=True); open(f'{OUT}/an87_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
