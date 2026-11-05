
"""ovo-29 analysis (prereg reports/_29_PREREG_magnets_vs_content.md): does store A win over random keeping because its high-score entries are
attention magnets rather than evidence? Usage: python analyze_r29.py  -> results/r29/summary.txt, summary.json"""
import numpy as np, json, sys
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench')
from r29lib import *
THR = 120.0; OUT = f'{B}/results/r29'
P = {}; NORM = {}; STAB = {}; CTX = []
for v in VIDS:
    z = load(v); assert z['layers'].tolist() == [3, 7, 11, 15, 19, 23, 27, 31]; k = z['kind']; S = np.where(k == 1)[0]; sink = np.where(k == 0)[0]; nS = len(S)
    sc = z['score'][S]; nT = int(np.ceil(0.125 * nS)); top = np.zeros(nS, bool); top[np.argsort(-sc, kind='stable')[:nT]] = True
    chkS = z['chk'][S]; A = z['A']; AL = z['Alast']; rows = []
    evu = np.zeros(nS, bool)
    for i, qid in enumerate(z['qid']):
        ab = span(v, qid); E = inspan(chkS, ab) if (ab is not None and ab[1] - ab[0] <= THR) else None
        if E is not None: evu |= E
        r = dict(qid=int(qid), nE=int(E.sum()) if E is not None else 0, cS=(E.sum() / nS) if E is not None else np.nan, correct=bool(z['pred'][i] == z['gt'][i]))
        for tag, X in (('all', A), ('last', AL)):
            a = X[i][:, :, S]; aSk = X[i][:, :, sink].sum(-1)                    # (8, 16, nS), (8, 16)
            mS = a.sum(-1); mT = a[:, :, top].sum(-1)
            # head-mean attention per layer (primary), and per head
            hmS = mS.mean(1); hmT = mT.mean(1); hSk = aSk.mean(1)
            r[f'ri_{tag}'] = (hmT / hmS) / (nT / nS)                              # (8,) store-only denominator
            r[f'ri_sink_{tag}'] = (hmT / (hmS + hSk)) / 0.125                     # 14 sinks added to the denominator
            r[f'ri_head_{tag}'] = (mT / mS) / (nT / nS)                           # (8, 16)
            if E is not None and E.any():
                mE = a[:, :, E].sum(-1).mean(1); r[f'sE_{tag}'] = mE / hmS                     # evidence share of store attention (8,)
                r[f'sEtot_{tag}'] = mE                                                        # evidence share of ALL attention (8,)
                r[f'rii_{tag}'] = r[f'sE_{tag}'] / r['cS']
                mEt = a[:, :, E & top].sum(-1).mean(1); r[f'sE_intop_{tag}'] = mEt / hmS
        r['ev_in_top'] = float(top[E].mean()) if (E is not None and E.any()) else np.nan
        rows.append(r)
        if tag == 'last': pass
    P[v] = rows
    # context: attention shares (layer, head, prompt-token mean)
    CTX.append(dict(video=v, sink=float(A[:, :, :, sink].sum(-1).mean()), store=float(A[:, :, :, S].sum(-1).mean()), recent=float(A[:, :, :, k == 2].sum(-1).mean()),
                    own=float(z['own'].mean()), nS=nS, nT=nT, nq=len(z['qid']), ev_union_share=float(evu.mean())))
    # (iii) key norms (pre-RoPE, mean over the 4 KV heads)
    kn = z['knorm'][:, :, S].mean(1)                                              # (8, nS)
    am = A[:, :, :, S].mean((0, 2))                                               # (8, nS) attention per entry, mean over questions and heads
    NORM[v] = dict(top=[np.percentile(kn[j][top], [25, 50, 75]).tolist() for j in range(8)], rest=[np.percentile(kn[j][~top], [25, 50, 75]).tolist() for j in range(8)],
                   ev=[np.percentile(kn[j][evu], [25, 50, 75]).tolist() for j in range(8)] if evu.any() else None,
                   nonev=[np.percentile(kn[j][~evu], [25, 50, 75]).tolist() for j in range(8)],
                   auc_norm_top=[auroc(kn[j], top) for j in range(8)], auc_norm_ev=[auroc(kn[j], evu) for j in range(8)],
                   auc_score_ev=auroc(sc, evu), rho_norm_att=[float(spearmanr(kn[j], am[j])[0]) for j in range(8)],
                   rho_score_att=[float(spearmanr(sc, am[j])[0]) for j in range(8)])
    # magnet stability across questions: per-entry attention (layer+head mean) correlated between questions of the same video
    aq = A[:, :, :, S].mean((1, 2))                                               # (nq, nS)
    rk = np.array([rankdata(x) for x in aq]); C = np.corrcoef(rk); iu = np.triu_indices(len(aq), 1)
    t1 = [set(np.argsort(-x)[:max(1, nS // 100)]) for x in aq]; ov = [len(t1[a_] & t1[b_]) / len(t1[a_]) for a_, b_ in zip(*iu)]
    STAB[v] = dict(rho_between_q=float(np.median(C[iu])), top1pct_overlap=float(np.mean(ov)))
vids = VIDS
def qs(vs, need=None): return [r for v in vs for r in P[v] if (need is None or need in r)]
def ri(tag, j=None, key='ri'):
    return lambda vs: float(np.mean([(r[f'{key}_{tag}'].mean() if j is None else r[f'{key}_{tag}'][j]) for r in qs(vs)]))
def rii(tag, j=None):          # pooled: sum of evidence attention shares / sum of evidence count shares (questions with >= 1 evidence entry)
    def f(vs):
        R = qs(vs, f'rii_{tag}')
        if j is None: return float(np.mean([sum(r[f'sE_{tag}'][l] for r in R) / sum(r['cS'] for r in R) for l in range(8)]))
        return float(sum(r[f'sE_{tag}'][j] for r in R) / sum(r['cS'] for r in R))
    return f
def rii_mean(tag): return lambda vs: float(np.mean([r[f'rii_{tag}'].mean() for r in qs(vs, f'rii_{tag}')]))
def rii_med(tag): return lambda vs: float(np.median([r[f'rii_{tag}'].mean() for r in qs(vs, f'rii_{tag}')]))
L = []; J = {}
nq = sum(len(P[v]) for v in vids); nqe = len(qs(vids, 'rii_all'))
L.append(f'ovo-29 magnets vs content | 5 videos, {nq} questions; questions with an evidence span <= {THR:.0f} s and >= 1 store entry inside: {nqe}')
for c in CTX: L.append(f"  {c['video']}: store {c['nS']} (top 12.5% = {c['nT']}), q {c['nq']}; attention shares sink {c['sink']:.3f} store {c['store']:.3f} recent {c['recent']:.3f} own {c['own']:.3f}; store share inside any <=120 s span {c['ev_union_share']:.3f}")
for tag in ('all', 'last'):
    L.append(f'\n== {"all prompt tokens (primary)" if tag == "all" else "last prompt token only (secondary)"} ==')
    t_ri = boot(ri(tag), vids); t_ris = boot(ri(tag, key='ri_sink'), vids); t_rii = boot(rii(tag), vids)
    t_riim = boot(rii_mean(tag), vids); t_riimed = boot(rii_med(tag), vids)
    J[tag] = dict(ratio_i=t_ri, ratio_i_with_sinks=t_ris, ratio_ii_pooled=t_rii, ratio_ii_mean=t_riim, ratio_ii_median=t_riimed)
    L.append(f'(i) top-12.5% store share / count share, layer mean: store-only denominator {fmt(t_ri, 2)}; sinks in denominator {fmt(t_ris, 2)}')
    L.append(f'(ii) evidence share / count share, layer mean: pooled {fmt(t_rii, 2)}; mean of per-question {fmt(t_riim, 2)}; median {fmt(t_riimed, 2)}')
    L.append('per layer: layer | (i) store-only | (i) with sinks | (ii) pooled | evidence share of all attention (mean) | evidence count share (mean)')
    J[tag]['per_layer'] = []
    for j in range(8):
        a_ = boot(ri(tag, j), vids); b_ = boot(ri(tag, j, key='ri_sink'), vids); c_ = boot(rii(tag, j), vids)
        R = qs(vids, f'rii_{tag}'); e1 = np.mean([r[f'sEtot_{tag}'][j] for r in R]); e2 = np.mean([r['cS'] for r in R])
        J[tag]['per_layer'].append(dict(layer=int([3, 7, 11, 15, 19, 23, 27, 31][j]), ri=a_, ri_sink=b_, rii=c_, ev_share_all=e1, ev_count_share=e2))
        L.append(f'  L{[3,7,11,15,19,23,27,31][j]:>2}: {fmt(a_, 2)} | {fmt(b_, 2)} | {fmt(c_, 2)} | {e1:.4f} | {e2:.4f}')
    H = np.array([r[f'ri_head_{tag}'] for r in qs(vids)]).mean(0)              # (8, 16) mean over questions
    L.append(f'per head (8x16, question mean): share of heads with (i) >= 2: {(H >= 2).mean():.2f}; median {np.median(H):.2f}; max {H.max():.2f}; min {H.min():.2f}')
    J[tag]['head_ri'] = H.tolist()
    if tag == 'all':
        R = qs(vids, 'rii_all'); f_in = np.mean([r['ev_in_top'] for r in R])
        sh_top = sum(r['sE_intop_all'].mean() for r in R) / sum(r['sE_all'].mean() for r in R)
        L.append(f'evidence store entries that are in the top 12.5%: {f_in:.3f} (count expectation 0.125); share of evidence attention coming from evidence entries in the top 12.5%: {sh_top:.3f}')
        J['ev_in_top'] = f_in; J['ev_att_from_top'] = sh_top
        cor = [r for r in R if r['correct']]; inc = [r for r in R if not r['correct']]
        L.append(f'(ii) pooled by answer correctness: correct n={len(cor)} {np.mean([sum(r["sE_all"][l] for r in cor)/sum(r["cS"] for r in cor) for l in range(8)]):.2f}; wrong n={len(inc)} {np.mean([sum(r["sE_all"][l] for r in inc)/sum(r["cS"] for r in inc) for l in range(8)]):.2f}')
# decision (pre-registered): kill if (i) store-only, all prompt tokens, layer mean < 2, OR (ii) pooled >= (i)
ri0 = J['all']['ratio_i'][0]; rii0 = J['all']['ratio_ii_pooled'][0]
kill1 = ri0 < 2; kill2 = rii0 >= ri0
L.append(f'\nDECISION: (i) = {ri0:.2f} ({"< 2 -> kill" if kill1 else ">= 2 passes"}); (ii) = {rii0:.2f} vs (i) {ri0:.2f} ({"(ii) >= (i) -> kill" if kill2 else "(ii) < (i) passes"}) => {"KILLED" if (kill1 or kill2) else "PASSED"}')
L.append(f'card thresholds (secondary, from M2 card / report card 2): (ii) >= 0.8 -> {"kill" if rii0 >= 0.8 else "pass"}; (ii) >= 1 -> {"kill" if rii0 >= 1 else "pass"}')
J['decision'] = dict(ri=ri0, rii=rii0, killed=bool(kill1 or kill2), kill_i=bool(kill1), kill_ii=bool(kill2))
L.append('\n== (iii) pre-RoPE key norm (mean over 4 KV heads), per layer: median [IQR] ==')
for j in range(8):
    tp = np.median([NORM[v]['top'][j][1] for v in vids]); rs = np.median([NORM[v]['rest'][j][1] for v in vids])
    ev = np.median([NORM[v]['ev'][j][1] for v in vids if NORM[v]['ev']]); ne = np.median([NORM[v]['nonev'][j][1] for v in vids])
    a1 = np.nanmean([NORM[v]['auc_norm_top'][j] for v in vids]); a2 = np.nanmean([NORM[v]['auc_norm_ev'][j] for v in vids])
    r1 = np.mean([NORM[v]['rho_norm_att'][j] for v in vids]); r2 = np.mean([NORM[v]['rho_score_att'][j] for v in vids])
    L.append(f'  L{[3,7,11,15,19,23,27,31][j]:>2}: top {tp:.1f} vs rest {rs:.1f} (AUROC norm->top {a1:.3f}); evidence {ev:.1f} vs non-evidence {ne:.1f} (AUROC norm->evidence {a2:.3f}); Spearman(norm, attention) {r1:.3f}; Spearman(A score, attention) {r2:.3f}')
L.append(f"AUROC(A score -> evidence, union of <=120 s spans), video mean: {np.nanmean([NORM[v]['auc_score_ev'] for v in vids]):.3f}")
L.append('\n== magnet stability across questions of the same video (per-entry attention, layer+head mean) ==')
for v in vids: L.append(f"  {v}: median Spearman between questions {STAB[v]['rho_between_q']:.3f}; top-1% entry overlap between questions {STAB[v]['top1pct_overlap']:.3f} (chance 0.01)")
J['norm'] = NORM; J['stab'] = STAB; J['ctx'] = CTX; J['n_q'] = nq; J['n_q_ev'] = nqe
open(f'{OUT}/summary.txt', 'w').write('\n'.join(L) + '\n'); json.dump(J, open(f'{OUT}/summary.json', 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
print('\n'.join(L))

