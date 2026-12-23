"""ovo-178 (2026-12-24): exact T013 crowding median for the current rule (base) on the ovo-162 stores, with a 95% video-level
bootstrap (1,000 draws, seed 0). an_evkept.py prints the same median rounded to 3 digits (0.400); the T013 rule's threshold is 0.40.
Unit = (store layer, KV head, video); share of stored entries held by the busiest 10% of seconds in memory.
Usage: python an178.py [results/r162/lvb]"""
import sys, os, glob, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results/r162/lvb')
per_v = {}
for f in sorted(glob.glob(os.path.join(D, '*.store.npz'))):
    Z = np.load(f); v = os.path.basename(f)[:-len('.store.npz')]
    for k in Z.files:
        if not k.startswith('base__L') or Z[k].size == 0: continue
        A = Z[k]
        for h in range(A.shape[0]):
            c = np.bincount(A[h][A[h] >= 0]); c = np.sort(c[c > 0])[::-1]
            per_v.setdefault(v, []).append(c[:max(1, int(np.ceil(0.1 * c.size)))].sum() / c.sum())
cr = np.concatenate([np.array(x) for x in per_v.values()]); vs = list(per_v); rng = np.random.default_rng(0)
bs = [np.median(np.concatenate([per_v[vs[i]] for i in rng.integers(0, len(vs), len(vs))])) for _ in range(1000)]
vm = np.array([np.mean(per_v[v]) for v in vs])
print(f'units {cr.size}, videos {len(vs)}; busiest 10% share: median {np.median(cr):.5f} [95% video bootstrap {np.percentile(bs, 2.5):.4f}, '
      f'{np.percentile(bs, 97.5):.4f}], mean {cr.mean():.4f}, quartiles {np.percentile(cr, 25):.3f} / {np.percentile(cr, 75):.3f}; '
      f'videos with mean >= 0.40: {int((vm >= 0.4).sum())} of {vm.size}')
