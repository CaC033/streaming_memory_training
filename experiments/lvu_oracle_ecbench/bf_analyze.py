import glob, json, os, numpy as np
from sklearn.metrics import roc_auc_score
fs = sorted(glob.glob('results/bf_write/*.npz')); rng = np.random.default_rng(0)
recs = []
for f in fs:
    z = np.load(f, allow_pickle=True); fps = float(z['fps']); t = z['t_pair_frame']; labs = json.loads(str(z['labels']))
    bounds = [l['start'] for l in labs[1:]]
    lab = []; 
    for tt in t:
        L = [l for l in labs if l['start'] <= tt < l['end']]; lab.append(L[0]['label'] if L else 'SIL')
    sil = np.array([l == 'SIL' for l in lab]); near = np.array([any(abs(tt - b) <= fps for b in bounds) for tt in t])
    keep = np.arange(len(t)) >= 10
    recs.append(dict(v=os.path.basename(f)[:-4], sil=sil[keep], near=near[keep], drift=z['drift'][keep], beta=z['beta'][keep], resid=z['resid'][keep],
                     pix=z['pix_between'][keep], pixw=z['pix_within'][keep], feat=z['feat_diff'][keep]))
def zs(x):
    x = np.asarray(x, float); m = np.nanmean(x, 0); s = np.nanstd(x, 0) + 1e-9; return (x - m) / s
print('videos', len(recs), 'pairs', sum(len(r['sil']) for r in recs), 'SIL pairs', sum(r['sil'].sum() for r in recs), 'action pairs', sum((~r['sil']).sum() for r in recs),
      'boundary pairs (action only)', sum((r['near'] & ~r['sil']).sum() for r in recs))
half = {r['v']: (i % 2) for i, r in enumerate(recs)}
def task_xy(rs, sig, task):
    X, Y = [], []
    for r in rs:
        x = zs(r[sig]);
        if task == 'action_vs_sil': y = ~r['sil']; m = np.ones_like(y)
        else: m = ~r['sil']; y = r['near']
        if y[m].min() == y[m].max(): continue
        X.append(x[m]); Y.append(y[m])
    return (np.concatenate(X), np.concatenate(Y)) if X else (None, None)
out = []
for task in ['action_vs_sil', 'boundary_vs_within_action']:
    A = [r for r in recs if half[r['v']] == 0]; Bv = [r for r in recs if half[r['v']] == 1]
    for sig in ['pix', 'pixw', 'feat']:
        x, y = task_xy(Bv, sig, task); xa, ya = task_xy(recs, sig, task)
        x = np.nan_to_num(x); xa = np.nan_to_num(xa)
        out.append(dict(task=task, signal=sig, head='-', auc_test_half=round(roc_auc_score(y, x), 3), auc_all=round(roc_auc_score(ya, xa), 3), n_pos=int(ya.sum()), n=len(ya)))
    for sig in ['drift', 'beta', 'resid']:
        xa_, ya_ = task_xy(A, sig, task); xb_, yb_ = task_xy(Bv, sig, task)
        xa_ = np.nan_to_num(xa_).reshape(len(ya_), -1); xb_ = np.nan_to_num(xb_).reshape(len(yb_), -1)
        aucA = np.array([roc_auc_score(ya_, xa_[:, h]) for h in range(xa_.shape[1])])
        best = int(np.argmax(np.abs(aucA - 0.5))); sign = 1 if aucA[best] >= 0.5 else -1
        aucB = roc_auc_score(yb_, sign * xb_[:, best])
        layer_med = np.median(aucA.reshape(-1, 32), 1)
        out.append(dict(task=task, signal=sig, head=f'linear layer #{best // 32} head {best % 32} (sign {sign:+d})', auc_test_half=round(aucB, 3), auc_select_half=round(float(aucA[best]), 3),
                        median_head_auc=round(float(np.median(aucA)), 3), frac_heads_auc_gt_0_6=round(float((aucA > 0.6).mean()), 3), best_layer_by_median=int(np.argmax(layer_med)), best_layer_median=round(float(layer_med.max()), 3)))
        # correlation of chosen head with feature difference baseline (all videos)
        xs, ys = task_xy(recs, sig, task); xs = np.nan_to_num(xs).reshape(len(ys), -1)[:, best]; xf, _ = task_xy(recs, 'feat', task); xp, _ = task_xy(recs, 'pix', task)
        out[-1]['corr_with_feat_diff'] = round(float(np.corrcoef(xs, np.nan_to_num(xf))[0, 1]), 3); out[-1]['corr_with_pix_diff'] = round(float(np.corrcoef(xs, np.nan_to_num(xp))[0, 1]), 3)
for o in out: print(o)
import csv
keys = sorted({k for o in out for k in o}, key=lambda k: ['task','signal','head','auc_test_half','auc_select_half','auc_all','median_head_auc','frac_heads_auc_gt_0_6','best_layer_by_median','best_layer_median','corr_with_feat_diff','corr_with_pix_diff','n_pos','n'].index(k))
with open('results/bf_write_summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out)
