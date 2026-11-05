import json, glob, os, csv, numpy as np
def load(d): return {json.load(open(f))['qid']: json.load(open(f)) for f in glob.glob(d + '/raw/*.json')}
A = {'Qwen3-VL-8B': load('results/pilot_v3'), 'Qwen3.5-9B': load('results/oracle_q35_9b'), 'Qwen3.5-35B-A3B': load('results/oracle_q35')}
common = sorted(set.intersection(*[set(v) for v in A.values()])); print('n common', len(common))
for q in common:
    for m in A: assert A[m][q]['S'] == A['Qwen3-VL-8B'][q]['S'], (m, q)
COND = [('C0', 'uniform over whole video, matched frame count, question first'),
        ('C1std', 'oracle evidence + distractors, video first'),
        ('C1', 'oracle evidence + distractors, question first'),
        ('C1m', 'same as above, manual decoding path (should equal generate)'),
        ('C2', 'per-segment count, summed'),
        ('C3', 'per-segment event lists in text, merged by the model'),
        ('C4in_qmid_10', 'keep 10% visual tokens per segment, question attention (mid layers)'),
        ('C4in_qearly_10', 'keep 10% per segment, question attention (early layers)'),
        ('C4in_gen_10', 'keep 10% per segment, generic-description attention'),
        ('C4in_rand_10', 'keep 10% per segment, random'),
        ('C4in_qmidG_10', 'keep 10% overall (global ranking), question attention'),
        ('C4in_qmid_25', 'keep 25% per segment, question attention (mid layers)'),
        ('C4in_qearly_25', 'keep 25% per segment, question attention (early layers)'),
        ('C4in_gen_25', 'keep 25% per segment, generic-description attention'),
        ('C4in_rand_25', 'keep 25% per segment, random'),
        ('C4in_qmidG_25', 'keep 25% overall (global ranking), question attention'),
        ('A4', 'always answer 4')]
D = dict(COND)
def val(r, c):
    if c == 'A4': return 4.0
    try: return float(r[c])
    except Exception: return np.nan
rng = np.random.default_rng(0)
def boot(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    b = rng.choice(d, (10000, len(d))).mean(1); return round(d.mean(), 2), round(np.percentile(b, 2.5), 2), round(np.percentile(b, 97.5), 2)
err, sgn, rows = {}, {}, []
for m, R in A.items():
    for c, desc in COND:
        v = np.array([val(R[q], c) for q in common]); g = np.array([float(R[q]['gt']) for q in common])
        err[(m, c)] = np.abs(v - g); sgn[(m, c)] = v - g
        rows.append(dict(model=m, condition=desc, MAE=round(float(np.nanmean(err[(m, c)])), 2), exact=int(np.nansum(err[(m, c)] == 0)),
                         mean_signed=round(float(np.nanmean(sgn[(m, c)])), 2), under=int(np.nansum(sgn[(m, c)] < 0)), over=int(np.nansum(sgn[(m, c)] > 0)), unparsed=int(np.isnan(v).sum()), n=len(common)))
for r in rows: print(r)
pairs = []
P = [('C1', 'C0'), ('C1', 'C1std'), ('C2', 'C1'), ('C3', 'C1'), ('C4in_qmid_10', 'C4in_rand_10'), ('C4in_qmid_10', 'C4in_gen_10'), ('C4in_qmid_10', 'C4in_qearly_10'),
     ('C4in_qmid_10', 'C1'), ('C4in_qmidG_10', 'C4in_qmid_10'), ('C4in_qmid_25', 'C4in_rand_25'), ('C4in_qmid_25', 'C1'), ('C1', 'A4')]
for m in A:
    for a, b in P:
        mu, lo, hi = boot(err[(m, a)] - err[(m, b)]); pairs.append(dict(comparison=f'{m}: [{D[a]}] minus [{D[b]}]', diff=mu, lo=lo, hi=hi))
for mm in ['Qwen3.5-9B', 'Qwen3.5-35B-A3B']:
    for c, desc in COND[:-1]:
        mu, lo, hi = boot(err[(mm, c)] - err[('Qwen3-VL-8B', c)]); pairs.append(dict(comparison=f'{mm} minus Qwen3-VL-8B: {desc}', diff=mu, lo=lo, hi=hi))
for p in pairs: print(p)
extra = []
for m, R in A.items():
    eq = sum(1 for q in common if R[q].get('C1m_out', R[q].get('C1m')) == R[q].get('C1_out')); 
    for rr in [10, 25]:
        sh = []
        for q in common:
            r = R[q]; E = set(r['E']); s = r[f'C4in_qmidG_{rr}_segshare']; tot = sum(s.values())
            sh.append(sum(v for k, v in s.items() if int(k) in E) / tot)
        extra.append(dict(model=m, budget=rr, evidence_segment_share_of_global_top_tokens=round(float(np.mean(sh)), 3), chance=0.5, manual_equals_generate=f'{eq}/{len(common)}'))
    fb = sum(1 for q in common if R[q].get('C3_fallback')); extra[-1]['C3_fallback_used'] = fb
for e in extra: print(e)
for name, L in [('metrics', rows), ('paired', pairs), ('extra', extra)]:
    keys = sorted({k for x in L for k in x}, key=lambda k: list(L[0]).index(k) if k in L[0] else 99)
    with open(f'results/oracle_q35/compare3_oracle_{name}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(L)
with open('results/oracle_q35/per_question3_oracle.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['qid', 'qtype', 'gt', 'n_evidence', 'n_segments_shown'] + [f'{m}|{c}' for m in A for c, _ in COND[:-1]])
    for q in common:
        r = A['Qwen3-VL-8B'][q]; w.writerow([q, r['qtype'], r['gt'], len(r['E']), len(r['S'])] + [A[m][q].get(c, '') for m in A for c, _ in COND[:-1]])

