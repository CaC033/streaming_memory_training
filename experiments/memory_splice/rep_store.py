"""Representation analysis: what do the two bounded stores keep? For each cached video (results/ucache), first C entries (C = 1024 / 4096) of
most-used single tokens vs grouped representatives + count: number of distinct 16 s chunks covered, share of chunks covered, normalised entropy of
the chunk distribution, mean pairwise cosine of layer-23 keys (redundancy), mean distance in time to nearest other stored entry.
t-SNE of layer-23 keys (heads concatenated) for 2 videos, coloured by time, both stores in the same embedding."""
import os, json, glob, numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
FL = [3, 7, 11, 15, 19, 23, 27, 31]; J = FL.index(23); OUT = 'results/rep_store'; os.makedirs(OUT, exist_ok=True)
rows = []; files = sorted(glob.glob('results/ucache/*.pt'))
for f in files:
    d = torch.load(f, weights_only=False); nC = d['chunks']; r = dict(video=d['video'], chunks=nC)
    for kind in ['tok', 'grp']:
        s = d[kind]
        for C in [1024, 4096]:
            ch = s['chunk'][:C].numpy(); u, cnt = np.unique(ch, return_counts=True); p = cnt / cnt.sum()
            K = s['K'][J][:, :C].float().permute(1, 0, 2).reshape(min(C, len(ch)), -1); K = torch.nn.functional.normalize(K, dim=-1)
            idx = torch.randperm(len(K), generator=torch.Generator().manual_seed(0))[:1024]; Ks = K[idx]; cs = (Ks @ Ks.T); m = cs[~torch.eye(len(Ks), dtype=bool)].mean()
            r[f'{kind}_{C}'] = dict(chunks_covered=int(len(u)), share_covered=round(len(u) / nC, 4), entropy=round(float(-(p * np.log(p)).sum() / np.log(nC)), 4),
                                    mean_key_cos=round(float(m), 4), mean_count=round(float(s['count'][:C].float().mean()), 2))
    rows.append(r); print(json.dumps(r), flush=True)
json.dump(rows, open(f'{OUT}/store_stats.json', 'w'), indent=1)
for f in files[:2]:
    d = torch.load(f, weights_only=False); X = []; lab = []; tt = []
    for kind in ['tok', 'grp']:
        s = d[kind]; C = 2048; K = s['K'][J][:, :C].float().permute(1, 0, 2).reshape(C, -1); X.append(torch.nn.functional.normalize(K, dim=-1).numpy()); lab += [kind] * C; tt += (s['chunk'][:C].numpy() * 16 / 60).tolist()
    Y = TSNE(2, init='pca', random_state=0, perplexity=40).fit_transform(np.concatenate(X)); lab = np.array(lab); tt = np.array(tt)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for a, kind, nm in [(ax[0], 'tok', 'most-used single tokens (top 2048)'), (ax[1], 'grp', 'grouped representatives (top 2048)')]:
        a.scatter(Y[lab != kind, 0], Y[lab != kind, 1], s=2, c='lightgrey'); sc = a.scatter(Y[lab == kind, 0], Y[lab == kind, 1], s=3, c=tt[lab == kind], cmap='viridis'); a.set_title(nm, fontsize=10)
    fig.colorbar(sc, ax=ax, label='time in video (min)'); fig.suptitle(f"{d['video']}: layer-23 keys, t-SNE (grey = the other store)", fontsize=10)
    fig.savefig(f"{OUT}/tsne_{d['video']}.png", dpi=130, bbox_inches='tight'); plt.close(fig)
print('ALL_DONE', flush=True)
