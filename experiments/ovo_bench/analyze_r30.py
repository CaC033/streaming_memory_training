
"""ovo-30 analysis, CPU step (prereg reports/_30_PREREG_foreign_replaceability.md). Usage: python analyze_r30.py -> results/r30/summary.txt/json"""
import numpy as np, json, sys
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench')
from r29lib import *
OUT = f'{B}/results/r30'; L = []; J = {}; PV = {}
def prank(x, y, c):   # Spearman partial correlation of x and y given c (rank residuals)
    rx, ry, rc = rankdata(x), rankdata(y), rankdata(c)
    ex = rx - np.polyval(np.polyfit(rc, rx, 1), rc); ey = ry - np.polyval(np.polyfit(rc, ry, 1), rc); return float(np.corrcoef(ex, ey)[0, 1])
for v in VIDS:
    z = load(v); D = np.load(f'{OUT}/dist_{v}.npz'); k = z['kind']; S = np.where(k == 1)[0]; chk = z['chk'][S]; nS = len(S)
    de, dc = D['d_euc'], D['d_cos']; assert de.shape[1] == nS
    comb = (de / np.median(de, 1, keepdims=True)).mean(0); combc = (dc / np.median(dc, 1, keepdims=True)).mean(0)
    att_l = z['A'][:, :, :, S].mean((0, 2)); att = att_l.mean(0); attL = z['Alast'][:, :, :, S].mean((0, 1, 2))
    kn = z['knorm'][:, :, S].mean(1); knc = (kn / np.median(kn, 1, keepdims=True)).mean(0)
    sp = {120: [], 30: [], 300: []}; yq = []
    for qid in z['qid']:
        ab = span(v, qid)
        if ab is None: continue
        for t in sp:
            if ab[1] - ab[0] <= t: sp[t].append(ab)
        if ab[1] - ab[0] <= 120:
            y_ = inspan(chk, ab)
            if y_.any(): yq.append(y_)
    Y = {t: (np.any([inspan(chk, ab) for ab in s], 0) if s else np.zeros(nS, bool)) for t, s in sp.items()}
    y = Y[120]
    PV[v] = dict(nS=nS, n_ev=int(y.sum()), auc=auroc(comb, y), rho=float(spearmanr(comb, att)[0]), auc_cos=auroc(combc, y), rho_cos=float(spearmanr(combc, att)[0]),
                 auc_l=[auroc(de[j], y) for j in range(8)], rho_l=[float(spearmanr(de[j], att_l[j])[0]) for j in range(8)],
                 auc_q=float(np.mean([auroc(comb, y_) for y_ in yq])) if yq else np.nan, n_q=len(yq), rho_last=float(spearmanr(comb, attL)[0]),
                 auc30=auroc(comb, Y[30]), auc300=auroc(comb, Y[300]), auc_norm=auroc(knc, y), rho_norm_dist=float(spearmanr(knc, comb)[0]),
                 rho_partial=prank(comb, att, knc), rho_norm_att=float(spearmanr(knc, att)[0]), inertia=D['inertia'].tolist(),
                 dist_ev_med=float(np.median(comb[y])) if y.any() else np.nan, dist_nonev_med=float(np.median(comb[~y])))
vids = VIDS
def m(key): return lambda vs: float(np.nanmean([PV[v][key] for v in vs]))
t_auc = boot(m('auc'), vids); t_rho = boot(m('rho'), vids)
L.append(f'ovo-30 foreign replaceability, CPU step | 5 videos; store entries per video {[PV[v]["nS"] for v in vids]}; evidence entries (union of <=120 s spans) {[PV[v]["n_ev"] for v in vids]}')
L.append(f'(i) AUROC(distance to nearest other-video prototype -> evidence), video mean: {fmt(t_auc)}  per video {[round(PV[v]["auc"], 3) for v in vids]}')
L.append(f'(ii) Spearman(distance, answer-time attention per entry), video mean: {fmt(t_rho)}  per video {[round(PV[v]["rho"], 3) for v in vids]}')
kill = (t_auc[0] < 0.55) and (t_rho[0] < 0.2)
L.append(f'DECISION (CPU step): AUROC {t_auc[0]:.3f} ({"<" if t_auc[0] < 0.55 else ">="} 0.55), Spearman {t_rho[0]:.3f} ({"<" if t_rho[0] < 0.2 else ">="} 0.2) => {"KILLED without GPU" if kill else "PASSES -> replacement step"}')
L.append('\n== secondary ==')
for key, nm in (('auc_cos', 'AUROC, 1 - max cosine'), ('rho_cos', 'Spearman, 1 - max cosine'), ('auc_q', 'AUROC per question (own span), question mean within video'),
                ('rho_last', 'Spearman with last-token attention'), ('auc30', 'AUROC, spans <= 30 s'), ('auc300', 'AUROC, spans <= 300 s'),
                ('auc_norm', 'AUROC of key norm alone -> evidence'), ('rho_norm_dist', 'Spearman(key norm, distance)'), ('rho_norm_att', 'Spearman(key norm, attention)'),
                ('rho_partial', 'partial Spearman(distance, attention | key norm)'), ('dist_ev_med', 'median distance, evidence'), ('dist_nonev_med', 'median distance, non-evidence')):
    t = boot(m(key), vids); J[key] = t; L.append(f'  {nm}: {fmt(t)}')
L.append('per layer (Euclidean distance of that layer; attention of that layer): layer | AUROC | Spearman')
for j in range(8):
    a_ = boot(lambda vs: float(np.mean([PV[v]['auc_l'][j] for v in vs])), vids); r_ = boot(lambda vs: float(np.mean([PV[v]['rho_l'][j] for v in vs])), vids)
    L.append(f'  L{[3,7,11,15,19,23,27,31][j]:>2}: {fmt(a_)} | {fmt(r_)}')
L.append('k-means mean squared distance per layer (first iter, iter 39, iter 40, target video mean): ' + str([[round(x, 1) for x in PV[vids[0]]['inertia'][j]] for j in range(8)]) + f' ({vids[0]})')
J.update(auc=t_auc, rho=t_rho, killed=bool(kill), per_video=PV)
open(f'{OUT}/summary.txt', 'w').write('\n'.join(L) + '\n'); json.dump(J, open(f'{OUT}/summary.json', 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
print('\n'.join(L))

