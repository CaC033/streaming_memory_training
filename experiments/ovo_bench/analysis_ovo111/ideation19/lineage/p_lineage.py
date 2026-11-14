
"""Which training stage created the shared direction in the projector output? Same metric as premiseB/p1b_flat.py (flattened 8x2048, seed 19, 8000 vectors). CPU only."""
import os, glob, numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))); torch.manual_seed(19); rng = np.random.default_rng(19)
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
def find(ck):
    if isinstance(ck, dict) and 'l1.weight' in ck: return ck
    if isinstance(ck, dict):
        for k, v in ck.items():
            if isinstance(v, dict):
                r = find(v)
                if r is not None:
                    if 'VIS_RMS' not in r and 'VIS_RMS' in ck: r = dict(r); r['VIS_RMS'] = ck['VIS_RMS']
                    return r
    return None
def load(path):
    raw = torch.load(path, map_location='cpu', weights_only=False); ck = find(raw)
    assert ck is not None, (path, list(raw)[:20] if isinstance(raw, dict) else type(raw))
    sc = float(ck['VIS_RMS']) if 'VIS_RMS' in ck else None
    P = {k: v.float() for k, v in ck.items() if torch.is_tensor(v) and not k.startswith(('lora.', 'gate.'))}; return sc, P
CKS = [('ovo-104 描述对齐（热身最终权重）', f'{B}/results/r104/warm/final.pt'),
       ('ovo-107 问答训练 第 0 步', f'{B}/results/r107/train_qw/val_step0.pt'),
       ('ovo-107 问答训练 第 50 步', f'{B}/results/r107/train_qw/val_step50.pt'),
       ('ovo-107 问答训练 第 100 步', f'{B}/results/r107/train_qw/val_step100.pt'),
       ('ovo-107 问答训练 第 200 步', f'{B}/results/r107/train_qw/val_step200.pt'),
       ('ovo-107 问答训练 第 296 步', f'{B}/results/r107/train_qw/val_step296.pt'),
       ('ovo-111 第 0 步', f'{B}/results/r111/train/val_step0.pt'),
       ('ovo-111 第 150 步', f'{B}/results/r111/train/val_step150.pt')]
fs = sorted(glob.glob(f'{B}/results/r111/tiles/*.npz')); Xall = np.concatenate([np.load(f)['tile'].astype(np.float32) for f in fs])
N = min(8000, len(Xall)); X = torch.from_numpy(Xall[rng.choice(len(Xall), N, replace=False)]); mu = X.mean(0); Xc = X - mu
C = (Xc.T @ Xc) / (N - 1); ev_, evec = torch.linalg.eigh(C); ev_ = ev_.clamp(min=0); Lc = evec * ev_.sqrt()
G0 = torch.randn(N, X.shape[1]) @ Lc.T
vf = sorted(glob.glob(f'{B}/results/r104/tiles/*.npz'))[:60]
XV = torch.from_numpy(np.concatenate([np.load(f)['tile'].astype(np.float32) for f in vf])) if vf else None
def common(Y):
    Yf = Y.reshape(len(Y), -1); m = Yf.mean(0); sh = 1 - float(((Yf - m) ** 2).sum() / (Yf ** 2).sum())
    Yn = F.normalize(Yf, dim=-1); s = Yn.sum(0); n = len(Yn); return sh, float((s @ s - n) / (n * (n - 1))), F.normalize(m, dim=0)
print('段向量：ovo-111 训练/验证流', tuple(Xall.shape), '取', N, '；Vript（ovo-104 热身用的数据，前 60 个文件）', None if XV is None else tuple(XV.shape))
a_, b_, _ = common(X[:, None, :]); print(f'输入（WeMM 段向量）：公共部分能量 {a_:.3f}，两两余弦 {b_:.3f}')
print('\n| 检查点 | VIS_RMS | 真实段向量：输出公共部分能量 | 两两余弦 | 均值为 0 的高斯输入：公共部分能量 | Vript 段向量：公共部分能量 | 输出平均方向与 ovo-111 第 0 步的余弦 | 第一层偏置范数 | 第二层偏置范数 |'); print('|---|---|---|---|---|---|---|---|---|')
REF = None; rows = []
with torch.no_grad():
    outs = {}
    for nm, p in CKS:
        if not os.path.exists(p): print(f'| {nm} | 文件不存在 {p} |'); continue
        sc, P = load(p); DOUT = P['gain'].numel(); M = P['l2.weight'].shape[0] // DOUT; DIN = P['l1.weight'].shape[1]
        if sc is None: sc = 1.0
        def fwd(x):
            h = (F.gelu(F.layer_norm(x, (DIN,)) @ P['l1.weight'].T + P['l1.bias']) @ P['l2.weight'].T + P['l2.bias']).view(-1, M, DOUT)
            return h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * sc * P['gain']
        c_, d_, m_ = common(fwd(X)); g_, _, _ = common(fwd(G0)); v_ = common(fwd(XV))[0] if XV is not None else float('nan')
        outs[nm] = (c_, d_, g_, v_, m_, sc, float(P['l1.bias'].norm()), float(P['l2.bias'].norm()), sorted(P))
    ref = outs.get('ovo-111 第 0 步', (None,) * 5)[4]
    for nm, (c_, d_, g_, v_, m_, sc, b1, b2, keys) in outs.items():
        cs = float(m_ @ ref) if ref is not None and m_.shape == ref.shape else float('nan')
        print(f'| {nm} | {sc:.4f} | {c_:.3f} | {d_:.3f} | {g_:.3f} | {v_:.3f} | {cs:+.3f} | {b1:.3f} | {b2:.3f} |')
    print('\n投影层参数名：', keys)
    # identity checks
    a = outs.get('ovo-104 描述对齐（热身最终权重）'); b = outs.get('ovo-107 问答训练 第 0 步')
    if a and b: print('ovo-104 热身最终权重 与 ovo-107 第 0 步 输出平均方向余弦', round(float(a[4] @ b[4]), 6))
    a = outs.get('ovo-107 问答训练 第 200 步'); b = outs.get('ovo-111 第 0 步')
    if a and b: print('ovo-107 第 200 步 与 ovo-111 第 0 步 输出平均方向余弦', round(float(a[4] @ b[4]), 6))

