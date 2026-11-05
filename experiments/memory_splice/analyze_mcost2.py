import json, glob, numpy as np, sys
from scipy.stats import spearmanr, rankdata
R = [json.loads(l) for f in sorted(glob.glob('results/mcost2/part*.jsonl')) for l in open(f)]
def auc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, bool); r = rankdata(x); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float('nan')
c = np.array([r['cost'] for r in R]); b = np.array([not r['same_seg'] for r in R]); pure = np.array([min(r['pur_a'], r['pur_b']) for r in R])
print('streams', len({r['qid'] for r in R}), 'pairs', len(R), 'boundary pairs', int(b.sum()))
print('error two units mean %.4f, merged %.4f' % (np.mean([r['err_two'] for r in R]), np.mean([r['err_merged'] for r in R])))
for nm, msk in [('within one segment', ~b), ('across a segment boundary', b)]:
    print(f'{nm}: cost mean %.4f median %.4f q10 %.4f q90 %.4f' % (c[msk].mean(), np.median(c[msk]), np.quantile(c[msk], .1), np.quantile(c[msk], .9)))
print('AUC of merge cost for boundary vs within: %.3f' % auc(c, b))
for li in (7, 15, 23, 31):
    x = np.array([r[f'chg_L{li}'] for r in R])
    print(f'L{li}: change AUC boundary %.3f | spearman(change, cost) all %.3f, within-segment %.3f' % (auc(x, b), spearmanr(x, c)[0], spearmanr(x[~b], c[~b])[0]))
mb = np.median(c[b]); mw = np.median(c[~b])
print('within-segment pairs costlier than the median boundary pair: %.3f' % (c[~b] > mb).mean())
print('boundary pairs cheaper than the median within-segment pair: %.3f' % (c[b] < mw).mean())
ev = np.array([r['ev_a'] and r['ev_b'] for r in R]); fil = np.array([r['role_a'] != 'evidence' and r['role_b'] != 'evidence' for r in R])
print('within evidence segment: cost mean %.4f (n %d); within filler: %.4f (n %d)' % (c[~b & ev].mean(), (~b & ev).sum(), c[~b & fil].mean(), (~b & fil).sum()))
L = np.array([r['cost_by_layer'] for r in R]); print('per-layer AUC boundary:', [round(auc(L[:, i], b), 3) for i in range(L.shape[1])])
print('per-layer mean cost within / across:', [(round(L[~b, i].mean(), 4), round(L[b, i].mean(), 4)) for i in range(L.shape[1])])
# relative cost
rc = np.array([r['cost'] / (r['err_two'] + 1e-8) for r in R]); print('relative cost AUC boundary %.3f; within %.3f across %.3f' % (auc(rc, b), np.median(rc[~b]), np.median(rc[b])))

for key in ['cos_cost', 'read_dist', 'read_dist_sq']:
    x = np.array([r[key] for r in R])
    print(f'{key}: AUC boundary %.3f | within median %.4f across median %.4f | spearman with L23 change all %.3f within %.3f' % (auc(x, b), np.median(x[~b]), np.median(x[b]), spearmanr(x, [r['chg_L23'] for r in R])[0], spearmanr(x[~b], [r['chg_L23'] for r, bb in zip(R, b) if not bb])[0]))
print('cos error two units %.4f merged %.4f' % (np.mean([r['cos_err_two'] for r in R]), np.mean([r['cos_err_merged'] for r in R])))
x = np.array([r['read_dist'] for r in R]); xb = np.median(x[b]); print('read_dist: within-segment pairs above the median boundary pair %.3f; boundary pairs below the median within pair %.3f' % ((x[~b] > xb).mean(), (x[b] < np.median(x[~b])).mean()))
RL = np.array([r['read_dist_by_layer'] for r in R]); print('read_dist per-layer AUC boundary:', [round(auc(RL[:, i], b), 3) for i in range(RL.shape[1])])
print('spearman(read_dist, writer cost) %.3f, (read_dist, cos_cost) %.3f' % (spearmanr(x, c)[0], spearmanr(x, [r['cos_cost'] for r in R])[0]))

F_ = np.array([r['read_dist'] for r in R])
for nm in ['self', 'next', 'next3']:
    key = f'read_dist_online_{nm}'; m_ = np.array([key in r for r in R]); x = np.array([r.get(key, np.nan) for r in R])
    print(f'{key}: n {m_.sum()} | Spearman with future read distance all %.3f within-segment %.3f | boundary AUC %.3f' % (spearmanr(x[m_], F_[m_])[0], spearmanr(x[m_ & ~b], F_[m_ & ~b])[0], auc(x[m_], b[m_])))
x23 = np.array([r['chg_L23'] for r in R]); print('L23 change vs future read distance: Spearman all %.3f within %.3f' % (spearmanr(x23, F_)[0], spearmanr(x23[~b], F_[~b])[0]))
