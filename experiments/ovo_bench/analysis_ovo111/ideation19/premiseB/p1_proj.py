
"""ideation19 premise B, task 1: does the projector (ovo-111 val_step0 / val_step150) create the common direction itself, and how does it treat
mean / random de-meaned / option-discriminating input directions? CPU, float32, dropout off (eval forward re-implemented from m100lib.Proj100)."""
import os, glob, json, numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))); torch.manual_seed(19); rng = np.random.default_rng(19)
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
def load(path):
    ck = torch.load(path, map_location='cpu', weights_only=False); sc = float(ck.pop('VIS_RMS'))
    P = {k: v.float() for k, v in ck.items() if not k.startswith(('lora.', 'gate.'))}; return sc, P
CK = {s: load(f'{B}/results/r111/train/val_step{s}.pt') for s in (0, 150)}
sc0, P0 = CK[0]; DOUT = P0['gain'].numel(); M = P0['l2.weight'].shape[0] // DOUT; DIN = P0['l1.weight'].shape[1]
print('projector keys', sorted(P0), 'm', M, 'dout', DOUT, 'din', DIN, 'VIS_RMS', sc0, CK[150][0])
def pre(P, x): return F.gelu(F.layer_norm(x, (DIN,)) @ P['l1.weight'].T + P['l1.bias'])
def fwd(P, sc, x, raw=False):
    h = (pre(P, x) @ P['l2.weight'].T + P['l2.bias']).view(-1, M, DOUT)
    return h if raw else h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * sc * P['gain']
# ---- inputs: WeMM 30-s segment vectors of the training/validation streams (results/r111/tiles) and LVBench (results/r101/r83v/v)
fs = sorted(glob.glob(f'{B}/results/r111/tiles/*.npz')); Xall = np.concatenate([np.load(f)['tile'].astype(np.float32) for f in fs])
XL = np.concatenate([np.load(f)['tile'].astype(np.float32) for f in sorted(glob.glob(f'{B}/results/r101/r83v/v/*.npz'))])
print('segment vectors: train/val streams', Xall.shape, 'from', len(fs), 'videos; LVBench', XL.shape, '; mean norm', round(float(np.linalg.norm(Xall, axis=1).mean()), 4))
N = min(8000, len(Xall)); X = torch.from_numpy(Xall[rng.choice(len(Xall), N, replace=False)]); mu = X.mean(0); Xc = X - mu
C = (Xc.T @ Xc) / (N - 1); ev_, evec = torch.linalg.eigh(C); ev_ = ev_.clamp(min=0); Lc = evec * ev_.sqrt()   # C = Lc Lc^T
cum = torch.cumsum(ev_.flip(0), 0) / ev_.sum(); K95 = int((cum < 0.95).sum()) + 1; PC = evec.flip(1)[:, :K95]   # de-meaned segment subspace (95 % variance)
print('input: mean-vector norm', round(float(mu.norm()), 4), '; mean |x - mu|', round(float(Xc.norm(dim=1).mean()), 4), '; PCs for 95 % of the de-meaned variance', K95)
def e1(Mx):
    """uncentered energy share of the first singular direction of the rows; returns (share, unit direction)."""
    U, S, Vh = torch.linalg.svd(Mx, full_matrices=False); v = Vh[0] * torch.sign(Vh[0].sum()); return float(S[0] ** 2 / (S ** 2).sum()), v
cos = lambda a, b: float(F.cosine_similarity(a.flatten()[None], b.flatten()[None]))
INP = {'real (train/val segments)': X,
       'Gaussian same mean + covariance': mu + torch.randn(N, DIN) @ Lc.T,
       'Gaussian same covariance, mean 0': torch.randn(N, DIN) @ Lc.T,
       'isotropic Gaussian, mean 0 (same total variance)': torch.randn(N, DIN) * float((ev_.sum() / DIN).sqrt()),
       'isotropic Gaussian + real mean': mu + torch.randn(N, DIN) * float((ev_.sum() / DIN).sqrt()),
       'real LVBench segments': torch.from_numpy(XL)}
print('\n## (a) 第一主方向的能量占比（不去均值，所有软 token 叠在一起）与和真实输入第一主方向的余弦\n')
print('| 检查点 | 输入 | 输入第一方向能量占比 | 输出第一方向能量占比 | 输出第一方向与真实输入输出第一方向的余弦 | 投影前（RMS 归一前）第一方向能量占比 |'); print('|---|---|---|---|---|---|')
U1 = {}
with torch.no_grad():
    for s, (sc, P) in CK.items():
        ref = None
        for nm, Z in INP.items():
            ein, _ = e1(Z); Y = fwd(P, sc, Z).reshape(-1, DOUT); eo, u = e1(Y); er, _ = e1(fwd(P, sc, Z, raw=True).reshape(-1, DOUT))
            if ref is None: ref = u; U1[s] = u
            print(f'| step{s} | {nm} | {ein:.3f} | {eo:.3f} | {cos(u, ref):+.3f} | {er:.3f} |')
        for nm, z in (('只输入均值向量', mu[None]), ('输入全 0', torch.zeros(1, DIN))):
            Y = fwd(P, sc, z).reshape(-1, DOUT); print(f'| step{s} | {nm}（{M} 个 token 的平均方向） | — | — | {cos(Y.mean(0), U1[s]):+.3f} | — |')
        b2 = (P['l2.bias'].view(M, DOUT)); print(f"| step{s} | 只有第二层偏置 l2.bias × gain（{M} 个 token 平均方向） | — | — | {cos((b2 * P['gain']).mean(0), U1[s]):+.3f} | — |")
    print(f'\n- 两个检查点的真实输入输出第一方向余弦：{cos(U1[0], U1[150]):+.4f}')
    # per-token check: share of each soft-token row energy on u1, real input
    for s, (sc, P) in CK.items():
        Y = fwd(P, sc, X); proj_ = (Y @ U1[s]); share = (proj_ ** 2).sum() / (Y ** 2).sum(); tokm = F.normalize(Y.mean(0), dim=-1)
        print(f'- step{s}：真实输入下软 token 在第一方向上的能量占比 {float(share):.3f}；{M} 个 token 位置各自的平均方向与第一方向余弦 {[round(float(v), 3) for v in tokm @ U1[s]]}')
        Yc = Y - Y.mean(0, keepdim=True); print(f'  每个 token 位置减去它在所有段上的平均后，剩余能量占原能量 {float((Yc ** 2).sum() / (Y ** 2).sum()):.3f}（= 随段变化的部分）')
        Xn = F.layer_norm(X, (DIN,)); print(f'  对照：输入（LayerNorm 后）减去均值后剩余能量占比 {float(((Xn - Xn.mean(0)) ** 2).sum() / (Xn ** 2).sum()):.3f}；原始输入 {float((Xc ** 2).sum() / (X ** 2).sum()):.3f}')
# ---- (b) directional gains through the Jacobian at real inputs
NX = 400; xs = X[rng.choice(N, NX, replace=False)]
TX = []
for f in sorted(glob.glob(f'{B}/results/r111/text/*.npz')):
    z = np.load(f); off = np.concatenate([[0], np.cumsum(z['nopt'])]); TX.append((z, off))
QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
DIFF = []
for z, off in TX:
    for i, qid in enumerate(z['ids']):
        if str(qid) not in QF: continue
        O = torch.from_numpy(z['tqo'][off[i]:off[i + 1]].astype(np.float32)); O = F.normalize(O, dim=-1); g = QF[str(qid)]['gt']
        for w in range(len(O)):
            if w != g: DIFF.append(O[g] - O[w])
DIFF = torch.stack(DIFF); print(f'\n## (b) 方向增益（在 {NX} 个真实段向量处求雅可比；方向都取单位长度）\n\n- 区分选项方向：{len(DIFF)} 个（正确选项文字向量 − 错误选项文字向量，来自 results/r111/text 的 {len(TX)} 个视频），投到段向量去均值后 95% 方差的 {K95} 维子空间')
Dp = DIFF @ PC @ PC.T; inpc = float((Dp.norm(dim=1) ** 2 / DIFF.norm(dim=1) ** 2).mean()); print(f'- 区分选项方向落在该子空间里的能量占比（平均）：{inpc:.3f}；随机各向同性方向的期望占比 {K95 / DIN:.3f}')
var_dir = lambda d: float(((Xc @ F.normalize(d, dim=-1).T) ** 2).mean())   # input variance along the direction
def dirs(k):
    r = torch.randn(k, DIN) @ Lc.T; iso = torch.randn(k, DIN); ix = torch.from_numpy(rng.choice(len(DIFF), k, replace=False))
    return {'均值方向': F.normalize(mu, dim=0)[None].repeat(k, 1), '去均值随机方向（按段向量协方差抽）': F.normalize(r, dim=-1), '各向同性随机方向': F.normalize(iso, dim=-1),
            '区分选项方向（投到去均值子空间）': F.normalize(Dp[ix], dim=-1), '区分选项方向（原始）': F.normalize(DIFF[ix], dim=-1), '段向量第一主成分': PC[:, 0][None].repeat(k, 1)}
from torch.func import jvp
K = 6; res = {s: {} for s in CK}
for s, (sc, P) in CK.items():
    u1 = U1[s]
    for j in range(NX):
        x = xs[j:j + 1]; y0 = fwd(P, sc, x)[0]; ny = float(y0.norm()); nx = float(x.norm())
        for nm, d in dirs(K).items():
            _, JD = jvp(lambda z: fwd(P, sc, z), (x.repeat(K, 1),), (d,))
            for t in range(K):
                jd = JD[t]; g = float(jd.norm()); gperp = float((jd - (jd @ u1)[:, None] * u1[None]).norm())
                res[s].setdefault(nm, []).append((g, gperp, g / ny * nx))
    print(f'\n### step{s}\n\n| 方向 | 输入方差（沿该方向） | ‖J d‖ 平均 | 与去均值随机方向之比 | 去掉公共方向后 ‖J d‖⊥ | ⊥ 之比 | 相对敏感度 (‖J d‖/‖P(x)‖)/(1/‖x‖) |'); print('|---|---|---|---|---|---|---|')
    ref = np.mean([a[0] for a in res[s]['去均值随机方向（按段向量协方差抽）']]); refp = np.mean([a[1] for a in res[s]['去均值随机方向（按段向量协方差抽）']])
    dd = dirs(200)
    for nm in res[s]:
        A = np.array(res[s][nm]); print(f'| {nm} | {var_dir(dd[nm]):.2e} | {A[:, 0].mean():.3f} | {A[:, 0].mean() / ref:.2f} | {A[:, 1].mean():.3f} | {A[:, 1].mean() / refp:.2f} | {A[:, 2].mean():.2f} |')
# ---- (c) weight change between step 0 and step 150
P1 = CK[150][1]; print('\n## (c) 训练 150 步前后的权重差\n')
with torch.no_grad():
    Xn = F.layer_norm(X, (DIN,)); muN = F.normalize(Xn.mean(0), dim=0); H0 = pre(P0, X); muH = F.normalize(H0.mean(0), dim=0)
    for nm in ('l1.weight', 'l2.weight', 'l1.bias', 'l2.bias', 'gain'):
        print(f'- {nm}：‖Δ‖/‖W‖ = {float((P1[nm] - P0[nm]).norm() / P0[nm].norm()):.4f}')
    dW1 = P1['l1.weight'] - P0['l1.weight']; U, S, Vh = torch.linalg.svd(dW1, full_matrices=False); e = S ** 2 / (S ** 2).sum()
    print(f'- ΔW1：最大奇异值能量占比 {float(e[0]):.3f}（前 5 个 {[round(float(v), 3) for v in e[:5]]}）')
    print(f'  最大右奇异向量与 LayerNorm 后输入均值方向的 |余弦| {abs(float(Vh[0] @ muN)):.3f}；与原始输入均值方向 {abs(cos(Vh[0], mu)):.3f}；与段向量第一主成分 {abs(float(Vh[0] @ PC[:, 0])):.3f}；随机水平约 {1 / np.sqrt(DIN):.3f}')
    print(f'  ΔW1 作用在均值方向上的能量占比 ‖ΔW1 μ̂‖²/‖ΔW1‖² = {float((dW1 @ muN).norm() ** 2 / (dW1 ** 2).sum()):.4f}；随机方向期望 {1 / DIN:.4f}；区分选项方向平均 {float(((dW1 @ F.normalize(Dp[:500], dim=-1).T) ** 2).sum(0).mean() / (dW1 ** 2).sum()):.4f}；去均值随机方向平均 {float(((dW1 @ F.normalize(torch.randn(500, DIN) @ Lc.T, dim=-1).T) ** 2).sum(0).mean() / (dW1 ** 2).sum()):.4f}')
    top10 = Vh[:10]; print(f'  前 10 个右奇异向量张成的子空间里，LN 后均值方向的能量占比 {float((top10 @ muN).norm() ** 2):.3f}（随机水平 {10 / DIN:.4f}）')
    dW2 = P1['l2.weight'] - P0['l2.weight']; U2, S2, Vh2 = torch.linalg.svd(dW2, full_matrices=False); e2 = S2 ** 2 / (S2 ** 2).sum()
    print(f'- ΔW2：最大奇异值能量占比 {float(e2[0]):.3f}（前 5 个 {[round(float(v), 3) for v in e2[:5]]}）')
    print(f'  最大右奇异向量与隐藏层平均激活方向的 |余弦| {abs(float(Vh2[0] @ muH)):.3f}（随机水平约 {1 / np.sqrt(dW2.shape[1]):.3f}）；ΔW2 作用在平均激活方向上的能量占比 {float((dW2 @ muH).norm() ** 2 / (dW2 ** 2).sum()):.4f}（随机 {1 / dW2.shape[1]:.4f}）')
    lu = U2[:, 0].view(M, DOUT); print(f"  最大左奇异向量每个 token 块与输出公共方向（step0，除以 gain 回到归一前空间）的 |余弦| {[round(abs(cos(lu[t], U1[0] / P0['gain'])), 3) for t in range(M)]}")
    # output-side: does training change the content part or the common part?
    Y0, Y1 = fwd(P0, sc0, X), fwd(P1, CK[150][0], X); dY = Y1 - Y0
    print(f'- 真实输入下输出变化 ΔY：‖ΔY‖/‖Y0‖ = {float(dY.norm() / Y0.norm()):.4f}；ΔY 在公共方向上的能量占比 {float(((dY @ U1[0]) ** 2).sum() / (dY ** 2).sum()):.3f}；ΔY 里随段变化的部分（每 token 位置减去段平均后）占 {float(((dY - dY.mean(0)) ** 2).sum() / (dY ** 2).sum()):.3f}')
    # content separation: cosine between soft tokens of different segments, real input
    for s, (sc, P) in CK.items():
        Y = F.normalize(fwd(P, sc, X[:2000]).reshape(2000, -1), dim=-1); cc = Y @ Y.T; off_ = cc[~torch.eye(2000, dtype=bool)]
        Yr = fwd(P, sc, X[:2000]); Yp = Yr - (Yr @ U1[s])[..., None] * U1[s]; Yp = F.normalize(Yp.reshape(2000, -1), dim=-1); cp = (Yp @ Yp.T)[~torch.eye(2000, dtype=bool)]
        xi = F.normalize(X[:2000], dim=-1); cx = (xi @ xi.T)[~torch.eye(2000, dtype=bool)]; xc = F.normalize(Xc[:2000], dim=-1); cxc = (xc @ xc.T)[~torch.eye(2000, dtype=bool)]
        print(f'- step{s}：不同段软 token（拉平）余弦平均 {float(off_.mean()):.3f}；去掉公共方向后 {float(cp.mean()):.3f}；对照：输入段向量余弦 {float(cx.mean()):.3f}，去均值后 {float(cxc.mean()):.3f}')
print('ALL_DONE')

