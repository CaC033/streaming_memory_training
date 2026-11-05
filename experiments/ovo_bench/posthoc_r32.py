
"""ovo-32 post-hoc readings (not in the pre-registration; labelled post hoc in the report): (a) M2 card 2's top-512 evidence share;
(b) all-span sensitivity with questions whose span leaves no negative store entry dropped (nan-safe)."""
import numpy as np, sys
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench')
from r29lib import *
P = {}
for v in VIDS:
    z = load(v); S = np.where(z['kind'] == 1)[0]; chk = z['chk'][S]; s_all = z['A'][:, :, :, S].mean((1, 2)); rows = []
    for i, qid in enumerate(z['qid']):
        ab = span(v, qid)
        if ab is None: continue
        y = inspan(chk, ab)
        if not y.any(): continue
        o = np.argsort(-s_all[i], kind='stable')[:512]
        rows.append(dict(w=ab[1] - ab[0], auc=auroc(s_all[i], y), p512=y[o].mean(), cS=y.mean()))
    P[v] = rows
def f(thr, key): return lambda vs: float(np.nanmean([r[key] for v in vs for r in P[v] if r['w'] <= thr]))
enr = lambda thr: (lambda vs: float(np.sum([r['p512'] for v in vs for r in P[v] if r['w'] <= thr]) / np.sum([r['cS'] for v in vs for r in P[v] if r['w'] <= thr])))
print('top-512 (<=120 s): evidence share', fmt(boot(f(120, 'p512'), VIDS), 4), 'count share', fmt(boot(f(120, 'cS'), VIDS), 4), 'enrichment', fmt(boot(enr(120), VIDS), 2))
na = sum(1 for v in VIDS for r in P[v] if np.isnan(r['auc']))
print('all spans (nan-safe): n', sum(len(P[v]) for v in VIDS), 'dropped (no negatives)', na, 'AUROC', fmt(boot(f(1e9, 'auc'), VIDS)), 'top-512 enrichment', fmt(boot(enr(1e9), VIDS), 2))

