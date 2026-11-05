"""CPU check on saved dumps: relative reconstruction error of pre-RoPE K and V for 2-bit / 4-bit coding with different bases:
none (plain), per-unit mean of the tokens (segment mean), per-chunk mean. Same tokens (top later-use) in every scheme."""
import glob, torch
def quant(x, bits, g=32):
    sh = x.shape; y = x.float().reshape(-1, g); lo = y.min(1, keepdim=True).values; hi = y.max(1, keepdim=True).values
    s = (hi - lo).clamp_min(1e-8) / (2 ** bits - 1); return (torch.round((y - lo) / s).clamp(0, 2 ** bits - 1) * s + lo).reshape(sh)
torch.set_num_threads(4)
for f in sorted(glob.glob('results/kvres/dump_*.pt')):
    D = torch.load(f, weights_only=False); sc = D['score']; idx = sc.argsort(descending=True)[:2727]; uid = D['uid']; ch = D['chid']
    for li, L in D['layers'].items():
        row = []
        for nm in ['k', 'v']:
            X = L[nm].float(); x = X[idx]
            base_u = torch.zeros_like(X); base_c = torch.zeros_like(X)
            for u in uid.unique(): m = uid == u; base_u[m] = X[m].mean(0)
            for cc in ch.unique(): m = ch == cc; base_c[m] = X[m].mean(0)
            for bits in [2, 4]:
                e = lambda rec: float(((rec - x) ** 2).sum() / (x ** 2).sum())
                row.append(f"{nm} {bits}-bit: plain {e(quant(x, bits)):.4f} | segment-mean base {e(base_u[idx] + quant(x - base_u[idx], bits)):.4f} | chunk-mean base {e(base_c[idx] + quant(x - base_c[idx], bits)):.4f}")
        print(f.split('/')[-1], 'layer', li); [print('   ', r) for r in row]
