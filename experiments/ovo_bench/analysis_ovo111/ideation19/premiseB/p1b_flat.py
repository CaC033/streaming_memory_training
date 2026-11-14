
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

cos = lambda a, b: float(F.cosine_similarity(a.flatten()[None], b.flatten()[None]))
def common(Y):
    """Y (n, M, DOUT) -> flattened: share of energy in the across-segment mean (= 1 - centred energy / total), mean pairwise cosine, unit mean vector."""
    Yf = Y.reshape(len(Y), -1); m = Yf.mean(0); sh = 1 - float(((Yf - m) ** 2).sum() / (Yf ** 2).sum())
    Yn = F.normalize(Yf, dim=-1); s = Yn.sum(0); n = len(Yn); pc = float((s @ s - n) / (n * (n - 1))); return sh, pc, F.normalize(m, dim=0)
INP = {'真实段向量（训练/验证流）': X, '同均值同协方差的高斯': mu + torch.randn(N, DIN) @ Lc.T, '同协方差、均值为 0 的高斯': torch.randn(N, DIN) @ Lc.T,
       '各向同性高斯、均值 0（总方差相同）': torch.randn(N, DIN) * float((ev_.sum() / DIN).sqrt()), '各向同性高斯 + 真实均值': mu + torch.randn(N, DIN) * float((ev_.sum() / DIN).sqrt()),
       '真实 LVBench 段向量': torch.from_numpy(XL)}
print('\n## (a′) 拉平（8×2048）后的公共部分：各段软 token 的平均向量占的能量、两两余弦平均、平均向量与真实输入平均向量的余弦\n')
print('| 检查点 | 输入 | 输入：公共部分能量 | 输入：两两余弦 | 输出：公共部分能量 | 输出：两两余弦 | 输出平均向量与真实输入时的余弦 |'); print('|---|---|---|---|---|---|---|')
MU = {}
with torch.no_grad():
    for s, (sc, P) in CK.items():
        ref = None
        for nm, Z in INP.items():
            a_, b_, _ = common(Z[:, None, :]); c_, d_, m_ = common(fwd(P, sc, Z))
            if ref is None: ref = m_; MU[s] = m_
            print(f'| step{s} | {nm} | {a_:.3f} | {b_:.3f} | {c_:.3f} | {d_:.3f} | {cos(m_, ref):+.3f} |')
        for nm, z in (('只输入均值向量', mu[None]), ('输入全 0', torch.zeros(1, DIN))):
            print(f'| step{s} | {nm} | — | — | — | — | {cos(fwd(P, sc, z), MU[s]):+.3f} |')
        hb = (P['l2.bias'].view(M, DOUT)); hb = hb / hb.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * sc * P['gain']
        print(f'| step{s} | 只用第二层偏置（过同样的归一化） | — | — | — | — | {cos(hb, MU[s]):+.3f} |')
        # share of the output's common part explained by the bias path: energy of the second-layer bias vs the mean pre-norm output
        H = fwd(P, sc, X, raw=True).reshape(N, -1); mH = H.mean(0); print(f'| step{s} | 归一前：平均输出里第二层偏置的成分（余弦 / 偏置范数÷平均输出范数） | — | — | — | — | {cos(P["l2.bias"], mH):+.3f} / {float(P["l2.bias"].norm() / mH.norm()):.2f} |')
    print(f'\n- 两个检查点真实输入的输出平均向量余弦 {cos(MU[0], MU[150]):+.4f}')
    Y0, Y1 = fwd(P0, sc0, X).reshape(N, -1), fwd(CK[150][1], CK[150][0], X).reshape(N, -1); dY = Y1 - Y0
    print(f'- 训练 150 步的输出变化 ΔY：‖ΔY‖/‖Y0‖ {float(dY.norm() / Y0.norm()):.4f}；ΔY 中所有段相同的部分占 {1 - float(((dY - dY.mean(0)) ** 2).sum() / (dY ** 2).sum()):.3f}；ΔY 的平均与原公共方向的余弦 {cos(dY.mean(0), MU[0]):+.3f}')
    Yc0 = Y0 - Y0.mean(0); Yc1 = Y1 - Y1.mean(0); print(f'- 随段变化部分的能量：step0 {float((Yc0 ** 2).sum() / (Y0 ** 2).sum()):.3f}，step150 {float((Yc1 ** 2).sum() / (Y1 ** 2).sum()):.3f}；两者随段变化部分逐段余弦平均 {float(F.cosine_similarity(Yc0, Yc1, dim=-1).mean()):.3f}')
# gains again, removing the flattened common direction
NX = 300; xs = X[rng.choice(N, NX, replace=False)]
TX = []
for f in sorted(glob.glob(f'{B}/results/r111/text/*.npz')):
    z = np.load(f); off = np.concatenate([[0], np.cumsum(z['nopt'])]); TX.append((z, off))
QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}; DIFF = []
for z, off in TX:
    for i, qid in enumerate(z['ids']):
        if str(qid) not in QF: continue
        O = F.normalize(torch.from_numpy(z['tqo'][off[i]:off[i + 1]].astype(np.float32)), dim=-1); g = QF[str(qid)]['gt']
        for w in range(len(O)):
            if w != g: DIFF.append(O[g] - O[w])
DIFF = torch.stack(DIFF); Dp = DIFF @ PC @ PC.T
def dirs(k):
    r = torch.randn(k, DIN) @ Lc.T; ix = torch.from_numpy(rng.choice(len(DIFF), k, replace=False))
    return {'均值方向': F.normalize(mu, dim=0)[None].repeat(k, 1), '去均值随机方向（按段向量协方差抽）': F.normalize(r, dim=-1), '各向同性随机方向': F.normalize(torch.randn(k, DIN), dim=-1),
            '区分选项方向（投到去均值子空间）': F.normalize(Dp[ix], dim=-1), '区分选项方向（原始）': F.normalize(DIFF[ix], dim=-1), '段向量第一主成分': PC[:, 0][None].repeat(k, 1)}
from torch.func import jvp
K = 6
print('\n## (b′) 方向增益，去掉的是拉平后的公共方向（输出平均向量）\n')
for s, (sc, P) in CK.items():
    u = MU[s]; res = {}
    for j in range(NX):
        x = xs[j:j + 1]
        for nm, d in dirs(K).items():
            _, JD = jvp(lambda z: fwd(P, sc, z), (x.repeat(K, 1),), (d,)); JD = JD.reshape(K, -1)
            g = JD.norm(dim=1); gp = (JD - (JD @ u)[:, None] * u[None]).norm(dim=1); res.setdefault(nm, []).append(torch.stack([g, gp], 1))
    print(f'### step{s}\n\n| 方向 | ‖J d‖ | 与去均值随机方向之比 | 去掉公共方向后 ‖J d‖⊥ | ⊥ 之比 | 变化落在公共方向上的能量占比 |'); print('|---|---|---|---|---|---|')
    R = {k: torch.cat(v).numpy() for k, v in res.items()}; ref = R['去均值随机方向（按段向量协方差抽）'].mean(0)
    for k, A in R.items(): print(f'| {k} | {A[:, 0].mean():.3f} | {A[:, 0].mean() / ref[0]:.2f} | {A[:, 1].mean():.3f} | {A[:, 1].mean() / ref[1]:.2f} | {1 - (A[:, 1] ** 2).mean() / (A[:, 0] ** 2).mean():.3f} |')
    print()
print('ALL_DONE')

