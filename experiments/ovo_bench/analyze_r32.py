
"""ovo-32 analysis (prereg reports/_32_PREREG_question_locates_evidence.md): can the question's own answer-time attention locate the
evidence entries in store A? Usage: python analyze_r32.py -> results/r32/summary.txt/json"""
import numpy as np, json, sys, os
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench')
from r29lib import *
OUT = f'{B}/results/r32'; os.makedirs(OUT, exist_ok=True); L = []; J = {}; P = {}
LAYS = [3, 7, 11, 15, 19, 23, 27, 31]
def top20(s, y):
    k = max(1, int(round(0.2 * len(s)))); o = np.argsort(-s, kind='stable')[:k]; return int(y[o].sum()), k
def nbh(s, chk, w=4):   # sum of scores of store entries within +-w s of each entry (segment score, M2 card 2 rule)
    T = int(chk.max()) + 1; per = np.bincount(chk, weights=s, minlength=T); cs = np.concatenate([[0], np.cumsum(per)])
    lo = np.clip(chk - w, 0, T); hi = np.clip(chk + w + 1, 0, T); return cs[hi] - cs[lo]
for v in VIDS:
    z = load(v); k = z['kind']; S = np.where(k == 1)[0]; chk = z['chk'][S].astype(int); nS = len(S)
    A = z['A'][:, :, :, S]; AL = z['Alast'][:, :, :, S]; sall = A.mean((1, 2)); rows = []
    for i, qid in enumerate(z['qid']):
        ab = span(v, qid)
        if ab is None: continue
        w = ab[1] - ab[0]; y = inspan(chk, ab)
        if not y.any(): continue
        s = sall[i]; h, kk = top20(s, y)
        oth = [auroc(sall[i2], y) for i2 in range(len(sall)) if i2 != i]
        r = dict(qid=int(qid), width=w, nE=int(y.sum()), cS=y.mean(), auc=auroc(s, y), hits=h, k=kk, correct=bool(z['pred'][i] == z['gt'][i]),
                 auc_l=[auroc(A[i, j].mean(0), y) for j in range(8)], auc_last=auroc(AL[i].mean((0, 1)), y), auc_nbh=auroc(nbh(s, chk), y),
                 auc_head=np.array([[auroc(A[i, j, hh], y) for hh in range(16)] for j in range(8)]), auc_other=float(np.nanmean(oth)) if oth else np.nan,
                 sE=float(s[y].sum() / s.sum()), auc_score=auroc(z['score'][S], y))
        rows.append(r)
    P[v] = rows
vids = VIDS
def Q(vs, thr=120): return [r for v in vs for r in P[v] if r['width'] <= thr]
def mean_of(key, thr=120, j=None): return lambda vs: float(np.mean([(r[key] if j is None else r[key][j]) for r in Q(vs, thr)]))
def enr(thr=120): return lambda vs: float(sum(r['hits'] for r in Q(vs, thr)) / sum(r['k'] * r['cS'] for r in Q(vs, thr)))
n = len(Q(vids)); nv = len({v for v in vids if any(r['width'] <= 120 for r in P[v])})
t_auc = boot(mean_of('auc'), vids); t_en = boot(enr(), vids)
prec = np.mean([r['hits'] / r['k'] for r in Q(vids)]); base = np.mean([r['cS'] for r in Q(vids)])
L.append(f'ovo-32 question locates evidence | questions with evidence span <= 120 s and >= 1 store entry inside: {n} (videos {nv}); store entries per video {[int(np.sum(load(v)["kind"] == 1)) for v in vids]}')
L.append(f'AUROC(answer-time attention of the question prompt tokens, mean over 8 layers x 16 heads -> evidence entries), question mean: {fmt(t_auc)}')
L.append(f'top 20% of store by this score: evidence share {prec:.4f} vs store evidence share {base:.4f} (count expectation); pooled enrichment {fmt(t_en, 2)}')
kill = t_auc[0] < 0.60
L.append(f'DECISION: AUROC {t_auc[0]:.3f} ({"< 0.60 -> KILLED" if kill else ">= 0.60 -> PASSED"})')
L.append('\n== secondary ==')
for key, nm in (('auc_last', 'last prompt token only'), ('auc_nbh', '+-4 s neighbourhood sum (segment score)'), ('auc_other', 'control: OTHER questions of the same video, their attention scored against this span'),
                ('auc_score', 'reference: A later-use score (question-agnostic)'), ('sE', 'evidence share of store attention')):
    t = boot(mean_of(key), vids); J[key] = t; L.append(f'  {nm}: {fmt(t)}')
d_oth = boot(lambda vs: float(np.mean([r['auc'] - r['auc_other'] for r in Q(vs)])), vids); J['own_minus_other'] = d_oth
L.append(f'  own question - other questions (paired): {fmt(d_oth)}')
L.append(f'  evidence count share (mean): {base:.4f}')
for thr in (30, 300, 1e9):
    t = boot(mean_of('auc', thr), vids); L.append(f'  spans <= {thr if thr < 1e9 else "any"} s: n {len(Q(vids, thr))}, AUROC {fmt(t)}, enrichment {fmt(boot(enr(thr), vids), 2)}')
L.append('per layer (head mean; best layer is post hoc): ' + ' | '.join(f'L{LAYS[j]} {fmt(boot(mean_of("auc_l", j=j), vids))}' for j in range(8)))
H = np.array([r['auc_head'] for r in Q(vids)]).mean(0); bj, bh = np.unravel_index(np.nanargmax(H), H.shape)
L.append(f'per head (post hoc): best L{LAYS[bj]} head {bh} AUROC {H[bj, bh]:.3f}; share of 128 heads with AUROC >= 0.60: {(H >= 0.6).mean():.3f}; median {np.nanmedian(H):.3f}')
cor = [r for r in Q(vids) if r['correct']]; inc = [r for r in Q(vids) if not r['correct']]
L.append(f'by correctness: correct n={len(cor)} AUROC {np.mean([r["auc"] for r in cor]):.3f}; wrong n={len(inc)} {np.mean([r["auc"] for r in inc]):.3f}')
J.update(auc=t_auc, enrichment=t_en, prec=prec, base=base, killed=bool(kill), n=n, n_videos=nv, head_auc=H.tolist(),
         rows={v: [{kk: vv for kk, vv in r.items() if kk != 'auc_head'} for r in P[v]] for v in vids})
open(f'{OUT}/summary.txt', 'w').write('\n'.join(L) + '\n'); json.dump(J, open(f'{OUT}/summary.json', 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
print('\n'.join(L))

