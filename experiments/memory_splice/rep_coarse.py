"""Representation analysis: why did the learned merged memory (Route 2 / stage-5 builder, results/rcache 'coarse') behave the same for own and other
video? For 20 videos: layer-23 keys and values of merged tokens vs real stored tokens ('raw', later-use top 4096). Per type: cosine of each token to its
own-video mean vs to other videos' means, silhouette by video, norm statistics, share of variance explained by the global mean (common offset).
t-SNE coloured by video for both types."""
import os, json, glob, numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.manifold import TSNE; from sklearn.metrics import silhouette_score
FL = [3, 7, 11, 15, 19, 23, 27, 31]; OUT = 'results/rep_coarse'; os.makedirs(OUT, exist_ok=True); NPER = 300
files = sorted(glob.glob('results/rcache/*.pt'))[:20]; D = {'coarse': {'K': [], 'V': []}, 'raw': {'K': [], 'V': []}}; vid = {'coarse': [], 'raw': []}; stats = {}
for vi, f in enumerate(files):
    d = torch.load(f, weights_only=False)
    for t in ['coarse', 'raw']:
        if d[t] is None: continue
        for j in [FL.index(23)]:
            K, V = d[t][j]; K = K[0].float().permute(1, 0, 2).reshape(K.shape[2], -1); V = V[0].float().permute(1, 0, 2).reshape(V.shape[2], -1)
            idx = torch.randperm(len(K), generator=torch.Generator().manual_seed(vi))[:NPER]
            D[t]['K'].append(K[idx]); D[t]['V'].append(V[idx]); vid[t] += [vi] * len(idx)
    print(os.path.basename(f), {t: (None if d[t] is None else int(d[t][0][0].shape[2])) for t in ['coarse', 'raw']}, flush=True); del d
res = {}
for t in ['coarse', 'raw']:
    for kv in ['K', 'V']:
        X = torch.cat(D[t][kv]); y = np.array(vid[t]); Xn = F.normalize(X, dim=-1)
        mus = torch.stack([Xn[torch.tensor(y == v)].mean(0) for v in sorted(set(y))]); g = Xn.mean(0)
        own = torch.stack([F.cosine_similarity(Xn[i], mus[y[i]], dim=0) for i in range(len(Xn))]).mean()
        oth = torch.stack([F.cosine_similarity(Xn[i][None], mus[[v for v in range(len(mus)) if v != y[i]]], dim=-1).mean() for i in range(len(Xn))]).mean()
        common = float((Xn @ F.normalize(g, dim=0)).pow(2).mean())
        res[f'{t} {kv}'] = dict(n=len(X), norm_mean=round(float(X.norm(dim=-1).mean()), 2), cos_to_own_video_mean=round(float(own), 4), cos_to_other_video_means=round(float(oth), 4),
                               silhouette_by_video=round(float(silhouette_score(Xn.numpy(), y, metric='cosine')), 4), share_along_global_mean=round(common, 4),
                               mean_video_centroid_cos=round(float((F.normalize(mus, dim=-1) @ F.normalize(mus, dim=-1).T)[~torch.eye(len(mus), dtype=bool)].mean()), 4))
        print(t, kv, res[f'{t} {kv}'], flush=True)
json.dump(res, open(f'{OUT}/coarse_stats.json', 'w'), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
for a, t, nm in [(ax[0], 'raw', 'real stored tokens (keys, layer 23)'), (ax[1], 'coarse', 'learned merged tokens (keys, layer 23)')]:
    X = F.normalize(torch.cat(D[t]['K']), dim=-1).numpy(); y = np.array(vid[t]); Y = TSNE(2, init='pca', random_state=0, perplexity=40, metric='cosine').fit_transform(X)
    a.scatter(Y[:, 0], Y[:, 1], s=2, c=y, cmap='tab20'); a.set_title(f"{nm}\nsilhouette by video {res[t + ' K']['silhouette_by_video']:.3f}", fontsize=10); a.set_xticks([]); a.set_yticks([])
fig.suptitle('t-SNE, colour = video (20 LVBench videos)', fontsize=10); fig.savefig(f'{OUT}/tsne_coarse_vs_raw.png', dpi=130, bbox_inches='tight')
print('ALL_DONE', flush=True)
