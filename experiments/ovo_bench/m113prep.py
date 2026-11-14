
"""ovo-113 card 2 maps (CPU): word-anchored linear maps WeMM text space -> Qwen3.5-2B input-embedding space, fitted on checker 2's 3,000
training-option words (analysis_ovo111/ideation19/checker2/f6_words.npz; LVBench option words excluded from the fit by construction).
X = nrm(WE - mean_fit), Y = nrm(QE - mean_fit); orthogonal (Procrustes) Mp = U V^T of X^T Y; least squares (ridge alpha 10, as checker 2's
LVBench check) Mr. rbar = mean |QE - mq| over the fit words (word-embedding scale). gmean = mean WeMM 30-s vector over the training-stream
videos (the prior sample of the online mean)."""
import json, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
nrm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
z = np.load(f'{B}/analysis_ovo111/ideation19/checker2/f6_words.npz'); nfit = int(z['nfit']); WE = z['WE'].astype(np.float64)[:nfit]; QE = z['QE'].astype(np.float64)[:nfit]
mw = WE.mean(0); mq = QE.mean(0); X = nrm(WE - mw); Y = nrm(QE - mq)
U, _, Vt = np.linalg.svd(X.T @ Y); Mp = U @ Vt
Mr = np.linalg.solve(X.T @ X + 10.0 * np.eye(X.shape[1]), X.T @ Y)
rbar = float(np.linalg.norm(QE - mq, axis=1).mean())
stems = {}
for f in ('streams_train_askall.json', 'streams_train_extra.json'):
    for s in json.load(open(f'{B}/data/vmt/{f}')):
        for pc in s['pieces']: stems[pc['stem']] = pc['source']
T = [np.load(f"{B}/results/r106/tiles/{st}.npz" if src == 'Panda-70M' else f"{B}/results/r111/tiles/{st}.npz")['tile'].astype(np.float64) for st, src in sorted(stems.items())]
T = np.concatenate(T); gmean = T.mean(0)
orth = float(np.abs(Mp.T @ Mp - np.eye(2048)).max())
fitr = [float(np.mean(np.argmax(nrm(X @ M) @ Y.T, 1) == np.arange(nfit))) for M in (Mp, Mr)]
np.savez(f'{B}/results/r113/map.npz', Mp=Mp.astype(np.float32), Mr=Mr.astype(np.float32), mq=mq.astype(np.float32), mw=mw.astype(np.float32), gmean=gmean.astype(np.float32), rbar=rbar, nfit=nfit)
print('fit words', nfit, 'videos', len(stems), 'tiles', T.shape[0], 'rbar', round(rbar, 4), '|mq|', round(float(np.linalg.norm(mq)), 4), 'orth err', orth, 'fit-word top1 (orth, ls)', fitr,
      'cos(gmean, word mean)', round(float(nrm(gmean) @ nrm(mw)), 3))

