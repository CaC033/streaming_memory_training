import glob, json, os, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LinearRegression
X, Y, T = [], [], []
for f in sorted(glob.glob('results/bf_write/*.npz')):
    z = np.load(f, allow_pickle=True); t = z['t_pair_frame']; labs = json.loads(str(z['labels']))
    lab = [next((l['label'] for l in labs if l['start'] <= tt < l['end']), 'SIL') for tt in t]
    keep = np.arange(len(t)) >= 10; b = z['beta'][keep][:, 1, 4]; b = (b - b.mean()) / (b.std() + 1e-9)
    X.append(b); Y.append(np.array([l != 'SIL' for l in lab])[keep]); T.append((np.arange(len(t)) / len(t))[keep])
X, Y, T = map(np.concatenate, (X, Y, T))
print('AUC of relative time position (earlier = action):', round(roc_auc_score(Y, -T), 3))
print('AUC of write gate layer#1 head 4:', round(roc_auc_score(Y, X), 3), '| corr with time position:', round(float(np.corrcoef(X, T)[0, 1]), 3))
res = X - LinearRegression().fit(T[:, None], X).predict(T[:, None])
print('AUC of write gate after regressing out time position:', round(roc_auc_score(Y, res), 3))
late = T > 0.7
print('within last 30% of each video: n SIL', int((~Y & late).sum()), 'n action', int((Y & late).sum()), '| AUC gate', round(roc_auc_score(Y[late], X[late]), 3), '| AUC time', round(roc_auc_score(Y[late], -T[late]), 3))
