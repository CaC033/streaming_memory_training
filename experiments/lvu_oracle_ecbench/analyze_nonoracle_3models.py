import json, glob, os, numpy as np, csv
def load(d): return {json.load(open(f))['qid']: json.load(open(f)) for f in glob.glob(d + '/raw/*.json')}
A = {'Qwen3-VL-8B': load('results/nonoracle_v1'), 'Qwen3.5-9B': load('results/nonoracle_q35_9b'), 'Qwen3.5-35B-A3B': load('results/nonoracle_q35')}
common = sorted(set.intersection(*[set(v) for v in A.values()]))
print('n common', len(common))
COND = [('C0d_std', 'uniform 768 frames, video then question'), ('C0d_q', 'uniform 768 frames, question first'),
        ('C0m', 'uniform, same frame count as model-selected'), ('N_thr', 'model-selected segments (p>0.5, cap 32)'),
        ('N_top', 'top 2x|evidence| segments by score'), ('C1noN', 'oracle evidence + equal distractors'), ('A4', 'always answer 4')]
def val(r, c):
    if c == 'A4': return 4.0
    try: return float(r[c])
    except Exception: return np.nan
rng = np.random.default_rng(0)
def boot(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    b = rng.choice(d, (10000, len(d))).mean(1); return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
rows = []; err = {}
for m, R in A.items():
    for c, desc in COND:
        e = np.array([abs(val(R[q], c) - float(R[q]['gt'])) for q in common]); err[(m, c)] = e
        ex = int(np.nansum(e == 0)); miss = int(np.isnan(e).sum())
        rows.append(dict(model=m, condition=desc, MAE=round(float(np.nanmean(e)), 2), exact=ex, n=len(common), unparsed=miss))
for r in rows: print(r)
pairs = []
for m in A:
    for c in ['C0d_q', 'C0m', 'N_thr', 'N_top', 'C1noN', 'A4']:
        mu, lo, hi = boot(err[(m, c)] - err[(m, 'C0d_std')]); pairs.append(dict(comparison=f'{m}: {dict(COND)[c]} minus uniform-768 video-first', diff=round(mu, 2), lo=round(lo, 2), hi=round(hi, 2)))
    mu, lo, hi = boot(err[(m, 'N_top')] - err[(m, 'C1noN')]); pairs.append(dict(comparison=f'{m}: top-2x|E| minus oracle', diff=round(mu, 2), lo=round(lo, 2), hi=round(hi, 2)))
for mm in ['Qwen3.5-9B', 'Qwen3.5-35B-A3B']:
    for c, desc in COND[:-1]:
        mu, lo, hi = boot(err[(mm, c)] - err[('Qwen3-VL-8B', c)]); pairs.append(dict(comparison=f'{mm} minus Qwen3-VL-8B: {desc}', diff=round(mu, 2), lo=round(lo, 2), hi=round(hi, 2)))
for p in pairs: print(p)
def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg): return np.nan
    gt = (pos[:, None] > neg[None]).mean(); eq = (pos[:, None] == neg[None]).mean(); return gt + 0.5 * eq
det = []
for m, R in A.items():
    P, N, aucs, rec_thr, rec_top, prec, frac, nsel = [], [], [], [], [], [], [], []
    for q in common:
        r = R[q]; sc = r.get('logodds') or r['p_yes']; E = set(r['E'])
        s = {int(k): float(v) for k, v in sc.items()}
        pos = [v for k, v in s.items() if k in E]; neg = [v for k, v in s.items() if k not in E]
        P += pos; N += neg; aucs.append(auc(pos, neg))
        thr = set(r['N_thr_segs']); top = set(r['N_top_segs'])
        rec_thr.append(len(thr & E) / len(E)); rec_top.append(len(top & E) / len(E))
        py = {int(k): float(v) for k, v in r['p_yes'].items()}
        pz = [k for k, v in py.items() if v > 0.5]; prec.append(len(set(pz) & E) / len(pz) if pz else np.nan)
        frac.append(len(pz) / len(py)); nsel.append(len(thr))
    det.append(dict(model=m, pooled_AUC=round(auc(P, N), 3), median_question_AUC=round(float(np.nanmedian(aucs)), 3),
                    recall_model_selected=round(float(np.mean(rec_thr)), 3), recall_top2E=round(float(np.mean(rec_top)), 3),
                    precision_p_gt_half=round(float(np.nanmean(prec)), 3), share_segments_p_gt_half=round(float(np.mean(frac)), 3),
                    mean_segments_selected=round(float(np.mean(nsel)), 1)))
for d in det: print(d)
os.makedirs('results/nonoracle_q35', exist_ok=True)
for name, L in [('metrics', rows), ('paired', pairs), ('detection', det)]:
    with open(f'results/nonoracle_q35/compare3_{name}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(L[0])); w.writeheader(); w.writerows(L)
with open('results/nonoracle_q35/per_question3.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['qid', 'qtype', 'gt', 'n_segments', 'n_evidence'] + [f'{m}|{c}' for m in A for c, _ in COND[:-1]])
    for q in common:
        r8 = A['Qwen3-VL-8B'][q]; w.writerow([q, r8['qtype'], r8['gt'], r8['n_segments'], len(r8['E'])] + [A[m][q].get(c, '') for m in A for c, _ in COND[:-1]])

