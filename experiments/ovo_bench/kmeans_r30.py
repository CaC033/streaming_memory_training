
"""ovo-30 CPU step (prereg reports/_30_PREREG_foreign_replaceability.md): for each video v and full-attention layer, k-means with 1,024
prototypes on the store keys (kind 1; pre-RoPE, the 4 KV heads concatenated -> 1,024 dims, float32) of the OTHER 4 videos; then each
store entry of v gets its distance to the nearest prototype (Euclidean; also 1 - max cosine). Lloyd, 40 iterations, init = 1,024 random
points (seed 0), empty clusters re-seeded at the farthest points. Output results/r30/dist_<v>.npz: d_euc, d_cos, near (8, nS), inertia."""
import torch, numpy as np, os, time
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
VIDS = ['f8DKD78BrQA', 'oZEVgDXJwCc', 'S8vPx-u9p_A', 'ihfjEFGdZdc', 'k2FIFQIYBvA']
OD = f'{B}/results/r30'; os.makedirs(OD, exist_ok=True); KK = 1024; IT = 40
X = {}
for v in VIDS:
    d = torch.load(f'{B}/results/lvb_kvcodec/{v}.pt', map_location='cpu', weights_only=False); S = d['kind'] == 1
    X[v] = [d['Kpre'][j][:, S].permute(1, 0, 2).reshape(int(S.sum()), -1).float().contiguous() for j in range(8)]; del d
    print('loaded', v, X[v][0].shape, flush=True)
def kmeans(Z, k, seed):
    g = torch.Generator().manual_seed(seed); n = len(Z); C = Z[torch.randperm(n, generator=g)[:k]].clone(); zz = (Z * Z).sum(1, keepdim=True); hist = []
    for it in range(IT):
        d2 = (zz - 2 * Z @ C.T + (C * C).sum(1)[None]).clamp_min(0); m, a = d2.min(1); hist.append(float(m.mean()))
        cnt = torch.bincount(a, minlength=k).float(); Cn = torch.zeros_like(C).index_add_(0, a, Z)
        emp = cnt == 0; C = torch.where(emp[:, None], C, Cn / cnt.clamp_min(1)[:, None])
        if emp.any(): C[emp] = Z[m.argsort(descending=True)[:int(emp.sum())]]
    return C, hist
for vi, v in enumerate(VIDS):
    t0 = time.time(); de, dc, nr, inert = [], [], [], []
    for j in range(8):
        Z = torch.cat([X[u][j] for u in VIDS if u != v]); C, h = kmeans(Z, KK, seed=vi * 8 + j)
        T = X[v][j]; d2 = ((T * T).sum(1, keepdim=True) - 2 * T @ C.T + (C * C).sum(1)[None]).clamp_min(0); m, a = d2.min(1)
        cs = torch.nn.functional.normalize(T, dim=1) @ torch.nn.functional.normalize(C, dim=1).T
        de.append(m.sqrt().numpy()); dc.append((1 - cs.max(1).values).numpy()); nr.append(a.numpy()); inert.append([h[0], h[-2], h[-1], float(m.mean())])
    np.savez(f'{OD}/dist_{v}.npz', d_euc=np.stack(de), d_cos=np.stack(dc), near=np.stack(nr), inertia=np.array(inert))
    print(v, 'sec %.0f' % (time.time() - t0), 'inertia first/last-1/last/target-mean per layer', [[round(x, 1) for x in r] for r in inert], flush=True)
print('KMEANS_DONE', flush=True)

