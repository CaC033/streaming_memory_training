import json, glob, csv, numpy as np
rng = np.random.default_rng(0)
def load(d): return {json.load(open(f))['qid']: json.load(open(f)) for f in glob.glob(d + '/raw/*.json')}
N = load('results/nonoracle_9b_full'); O = load('results/oracle_9b_full')
common = sorted(set(N) & set(O)); print('nonoracle', len(N), 'oracle', len(O), 'common', len(common))
def num(r, c):
    if c == 'A4': return 4.0
    try: return float(r[c])
    except Exception: return np.nan
CN = [('C0d_std', 'uniform 768 frames, video first'), ('C0d_q', 'uniform 768 frames, question first'), ('C0m', 'uniform, same frame count as model-selected'),
      ('N_thr', 'model-selected segments (p>0.5, cap 32)'), ('N_top', 'top 2x|evidence| segments by score (uses true evidence count)'), ('C1noN', 'oracle evidence + equal distractors (no clip count)')]
CO = [('C0', 'uniform, frame count matched to oracle'), ('C1std', 'oracle evidence + distractors, video first'), ('C1', 'oracle evidence + distractors, question first'),
      ('C2', 'per-segment counts summed'), ('C3', 'per-segment text event lists merged'),
      ('C4in_qmid_10', 'keep 10% per segment, question attention mid layers'), ('C4in_qearly_10', 'keep 10% per segment, question attention early layers'),
      ('C4in_gen_10', 'keep 10% per segment, generic-description attention'), ('C4in_rand_10', 'keep 10% per segment, random'),
      ('C4in_qmidG_10', 'keep 10% overall, question attention global ranking'),
      ('C4in_qmid_25', 'keep 25% per segment, question attention mid layers'), ('C4in_rand_25', 'keep 25% per segment, random')]
E = {}; rows = []
gt = np.array([float(N[q]['gt']) for q in common])
for src, R, C in [('nonoracle', N, CN), ('oracle', O, CO)]:
    for c, d in C + [('A4', 'always answer 4')]:
        v = np.array([num(R[q], c) for q in common]); e = v - gt; E[c] = np.abs(e)
        rows.append(dict(source=src, condition=d, n=len(common), MAE=round(float(np.nanmean(np.abs(e))), 2), exact=int(np.nansum(e == 0)),
                         exact_pct=round(100 * float(np.nanmean(e == 0)), 1), within1=int(np.nansum(np.abs(e) <= 1)), under=int(np.nansum(e < 0)), over=int(np.nansum(e > 0)),
                         mean_signed=round(float(np.nanmean(e)), 2), unparsed=int(np.isnan(v).sum())))
for r in rows: print(r)
def boot(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; b = rng.choice(d, (10000, len(d))).mean(1)
    return round(float(d.mean()), 2), round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2)
lab = dict(CN + CO + [('A4', 'always answer 4')])
P = [('N_thr', 'C0d_std'), ('N_thr', 'C0m'), ('N_top', 'C0d_std'), ('C1noN', 'C0d_std'), ('N_top', 'C1noN'), ('C0d_q', 'C0d_std'),
     ('C1', 'C0'), ('C1', 'C1std'), ('C2', 'C1'), ('C3', 'C1'), ('C4in_qmid_10', 'C4in_rand_10'), ('C4in_qmid_10', 'C4in_gen_10'),
     ('C4in_qmid_10', 'C4in_qearly_10'), ('C4in_qmid_10', 'C1'), ('C4in_qmid_25', 'C4in_rand_25'), ('C1', 'A4'), ('C1noN', 'A4'), ('N_thr', 'A4')]
pairs = []
for a, b in P:
    mu, lo, hi = boot(E[a] - E[b]); pairs.append(dict(comparison=f'[{lab[a]}] minus [{lab[b]}]', diff=mu, lo=lo, hi=hi))
for p in pairs: print(p)
ne = np.array([len(N[q]['E']) for q in common]); qt = np.array([N[q]['qtype'] for q in common])
groups = [('answer 1-2', (gt <= 2)), ('answer 3-5', (gt >= 3) & (gt <= 5)), ('answer 6-9', (gt >= 6) & (gt <= 9)), ('answer 10+', gt >= 10),
          ('evidence in 1 window', ne == 1), ('evidence in 2-3 windows', (ne >= 2) & (ne <= 3)), ('evidence in 4-7 windows', (ne >= 4) & (ne <= 7)), ('evidence in 8+ windows', ne >= 8)]
groups += [(f'type {t}', qt == t) for t in sorted(set(qt))]
brk = []
for gname, m in groups:
    if m.sum() == 0: continue
    row = dict(group=gname, n=int(m.sum()))
    for c, src in [('C1', O), ('C2', O), ('C3', O), ('C0', O), ('N_thr', N), ('A4', None)]:
        v = np.array([num(src[q], c) if src else 4.0 for q in common])[m]; e = v - gt[m]
        row[f'{lab[c]} | exact'] = int(np.nansum(e == 0)); row[f'{lab[c]} | MAE'] = round(float(np.nanmean(np.abs(e))), 2); row[f'{lab[c]} | signed'] = round(float(np.nanmean(e)), 2)
    brk.append(row)
for b in brk: print(b)
def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg): return np.nan
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())
Pp, Nn, aucs, rt, rtop, prec, frac = [], [], [], [], [], [], []
for q in common:
    r = N[q]; Ev = set(r['E']); s = {int(k): float(v) for k, v in r['logodds'].items()}
    pos = [v for k, v in s.items() if k in Ev]; neg = [v for k, v in s.items() if k not in Ev]
    Pp += pos; Nn += neg; aucs.append(auc(pos, neg))
    rt.append(len(set(r['N_thr_segs']) & Ev) / len(Ev)); rtop.append(len(set(r['N_top_segs']) & Ev) / len(Ev))
    pz = [k for k, v in s.items() if v > 0]; prec.append(len(set(pz) & Ev) / len(pz) if pz else np.nan); frac.append(len(pz) / len(s))
det = [dict(n=len(common), pooled_AUC=round(auc(Pp, Nn), 3), median_question_AUC=round(float(np.nanmedian(aucs)), 3), recall_model_selected=round(float(np.mean(rt)), 3),
            recall_top2E=round(float(np.mean(rtop)), 3), precision_p_gt_half=round(float(np.nanmean(prec)), 3), share_segments_p_gt_half=round(float(np.mean(frac)), 3))]
print(det)
ok = sum(1 for q in common if O[q].get('manual_equals_generate')); print('manual equals generate', ok, '/', len(common))
for name, L in [('metrics', rows), ('paired', pairs), ('breakdown', brk), ('detection', det)]:
    with open(f'results/full9b_{name}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(L[0])); w.writeheader(); w.writerows(L)
