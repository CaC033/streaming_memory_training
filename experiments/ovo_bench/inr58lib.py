"""ovo-58 (2026-11-04): per-video implicit representation of the visual tokens the LM receives.
Input (second k, merged-token row r, column c) -> 4096-d embedding (vision tower + merger output, pooler_output).
Multi-resolution hash grid over (t, y, x) + small MLP -> 256 coefficients -> mean + coeff @ basis (4096 x 256, PCA init).
Stored in fp16; byte size reported by nbytes_fp16()."""
import math, time, torch, torch.nn as nn, torch.nn.functional as Fn
TMAX = 4400.0
PR = (1, 2654435761, 805459861)
class HashINR(nn.Module):
    def __init__(s, L=16, logT=20, F=8, rt=(16, 4400), rs=(2, 16), hid=512, rank=256, D=4096):
        super().__init__(); T = 2 ** logT; s.L, s.T, s.F = L, T, F
        s.tab = nn.Parameter(torch.empty(L, T, F).uniform_(-1e-4, 1e-4))
        g = lambda a, b: [a * (b / a) ** (l / (L - 1)) for l in range(L)]
        res = torch.tensor([[a, b, b] for a, b in zip(g(*rt), g(*rs))], dtype=torch.float32)
        s.register_buffer('res', res)
        dense = torch.tensor([(math.floor(r[0]) + 2) * (math.floor(r[1]) + 2) ** 2 <= T for r in res.tolist()])
        s.register_buffer('dense', dense)
        s.register_buffer('dstr', torch.tensor([[1, math.floor(r[0]) + 2, (math.floor(r[0]) + 2) * (math.floor(r[1]) + 2)] for r in res.tolist()], dtype=torch.long))
        off = torch.tensor([[(i >> 0) & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], dtype=torch.long)
        s.register_buffer('off', off); s.register_buffer('pr', torch.tensor(PR, dtype=torch.long))
        s.mlp = nn.Sequential(nn.Linear(L * F, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, rank))
        s.basis = nn.Parameter(torch.zeros(rank, D)); s.register_buffer('mu', torch.zeros(D))
    def enc(s, x):   # x (B, 3) in [0, 1]
        p = x[:, None, :] * s.res[None]                       # (B, L, 3)
        p0 = p.floor(); w = p - p0; p0 = p0.long()
        c = p0[:, :, None, :] + s.off[None, None]             # (B, L, 8, 3)
        hd = (c * s.dstr[None, :, None, :]).sum(-1)
        hh = (c[..., 0] * s.pr[0]) ^ (c[..., 1] * s.pr[1]) ^ (c[..., 2] * s.pr[2])
        idx = torch.where(s.dense[None, :, None], hd, hh) % s.T
        idx = idx + (torch.arange(s.L, device=x.device) * s.T)[None, :, None]
        wt = torch.where(s.off[None, None].bool(), w[:, :, None, :], 1 - w[:, :, None, :]).prod(-1)   # (B, L, 8)
        f = s.tab.view(-1, s.F)[idx.view(-1)].view(*idx.shape, s.F).float()
        return (f * wt[..., None]).sum(2).reshape(x.shape[0], -1)
    def forward(s, x): return s.mu + s.mlp(s.enc(x)) @ s.basis
    def nbytes_fp16(s): return 2 * (sum(p.numel() for p in s.parameters()) + s.mu.numel())
def coords(k, hm, wm, dev, tshift=None):
    """coordinates of all merged tokens of second k (raster order, as the merger emits them)."""
    r = torch.arange(hm, device=dev).repeat_interleave(wm); cc = torch.arange(wm, device=dev).repeat(hm)
    t = torch.full_like(r, k if tshift is None else tshift, dtype=torch.float32)
    return torch.stack([(t + 0.5) / TMAX, (r.float() + 0.5) / hm, (cc.float() + 0.5) / wm], 1)
@torch.no_grad()
def decode(net, x, bs=65536):
    return torch.cat([net(x[i:i + bs]) for i in range(0, len(x), bs)]).to(torch.bfloat16)
def fit(net, X, XC, steps, bs=16384, lr_t=1e-2, lr_m=1e-3, lam=0.5, log=None, seed=0):
    """X (N, D) bf16 targets on GPU; XC (N, 3) coords. Loss = MSE / mean variance + lam (1 - cos)."""
    g = torch.Generator(device=X.device).manual_seed(seed); N = len(X)
    var = X[torch.randint(N, (65536,), device=X.device, generator=g)].float().var(0).mean()
    opt = torch.optim.Adam([dict(params=[net.tab], lr=lr_t, eps=1e-15, betas=(0.9, 0.99)),
                            dict(params=list(net.mlp.parameters()) + [net.basis], lr=lr_m)])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, i / steps))))
    t0 = time.time(); hist = []
    for it in range(steps):
        i = torch.randint(N, (bs,), device=X.device, generator=g); y = X[i].float(); yh = net(XC[i])
        mse = ((yh - y) ** 2).mean() / var; cos = Fn.cosine_similarity(yh, y, dim=-1).mean()
        loss = mse + lam * (1 - cos); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        if it % 500 == 0 or it == steps - 1:
            hist.append((it, round(float(mse), 4), round(float(cos), 4), round(time.time() - t0, 1)))
            if log: log(f'  step {it} nmse {float(mse):.4f} cos {float(cos):.4f} t {time.time() - t0:.1f}s')
    return hist
@torch.no_grad()
def pca_init(net, X, rank=256, n=131072, seed=0):
    g = torch.Generator(device=X.device).manual_seed(seed); S = X[torch.randint(len(X), (min(n, len(X)),), device=X.device, generator=g)].float()
    mu = S.mean(0); U, Sv, V = torch.pca_lowrank(S - mu, q=rank, center=False, niter=4)
    sd = Sv / math.sqrt(len(S)); net.mu.copy_(mu); net.basis.copy_((V * sd[None]).T)
    return mu, V                                               # V (D, rank)
def to_fp16_roundtrip(net):
    """quantise all stored tensors to fp16 (the stored form) and back to fp32 for decoding."""
    with torch.no_grad():
        for p in list(net.parameters()) + [net.mu]: p.copy_(p.half().float())
def load_net(path, dev):
    d = torch.load(path, map_location='cpu'); net = HashINR()
    missing, unexpected = net.load_state_dict({k: t.float() for k, t in d['sd'].items()}, strict=False)
    assert not unexpected and set(missing) <= {'res', 'dense', 'dstr', 'off', 'pr'}, (missing, unexpected)
    return net.to(dev).eval(), d
def uniform_kept(N, nkeep):
    """global flattened token indices kept by the byte-matched uniform store (every N/nkeep-th token)."""
    return torch.floor(torch.arange(nkeep, dtype=torch.float64) * (N / nkeep)).long()
def subset_fill(Xc, keep_local, hm, wm):
    """Xc (n, D) real tokens of one second; keep only keep_local (raster idx), fill others with the spatially nearest kept one."""
    n = hm * wm; dev = Xc.device; kl = keep_local.to(dev)
    r = torch.arange(n, device=dev) // wm; c = torch.arange(n, device=dev) % wm
    d = (r[:, None] - r[kl][None]) ** 2 + (c[:, None] - c[kl][None]) ** 2
    return Xc[kl[d.argmin(1)]]
