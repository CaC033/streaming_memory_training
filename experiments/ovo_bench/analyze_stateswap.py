"""Analysis for ovo-08 (ovo_stream10.py, results/lvb_stateswap): accuracy per reading, paired differences with 95% CI
(bootstrap over videos, 2,000 draws, seed 0), per-question flips, per task type, and the pre-registered coupling verdict.
Usage: python3 analyze_stateswap.py results/lvb_stateswap [out.json]"""
import os, sys, json, glob, collections
import numpy as np
D = sys.argv[1]; OUTF = sys.argv[2] if len(sys.argv) > 2 else D.rstrip('/') + '_summary.json'
R = collections.defaultdict(dict); G = {}; meta = {}
for f in sorted(x for x in glob.glob(D + '/*.jsonl') if os.path.isfile(x)):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r.get('kind') != 'q' or 'correct' not in r: continue
        R[r['id']][r['reading']] = r; meta[r['id']] = (r['video'], r['task'])
READ = ['main', 'no_store', 'other_store', 'state_reset', 'no_store_state_reset', 'own_state_roundtrip', 'other_state', 'no_store_other_state', 'other_store_other_state']
ids_all = sorted(R)
cov = {k: sum(k in R[i] for i in ids_all) for k in READ}
complete = [i for i in ids_all if all(k in R[i] for k in READ)]
print('questions', len(ids_all), 'complete (all readings)', len(complete), 'videos', len({meta[i][0] for i in complete})); print('coverage', cov)
gpus = collections.Counter(R[i]['main'].get('gpu') for i in complete); print('gpus', dict(gpus))
# sanity: roundtrip identical to main
mx = max(max(abs(a - b) for a, b in zip(R[i]['main']['logits'], R[i]['own_state_roundtrip']['logits'])) for i in complete)
print('own_state_roundtrip vs main max |logit diff|', mx)
# donor checks
same_donor = sum(R[i]['other_store'].get('donor') == R[i]['other_state'].get('state_donor') for i in complete)
print('other_store donor == state donor', same_donor, '/', len(complete))
dist = [R[i]['other_state']['state_rel_dist'] for i in complete]; print('state rel dist (donor vs own) median %.3f min %.3f' % (np.median(dist), min(dist)))
vids = sorted({meta[i][0] for i in complete}); vix = {v: j for j, v in enumerate(vids)}
C = {k: np.array([R[i][k]['correct'] for i in complete], float) for k in READ}
qv = np.array([vix[meta[i][0]] for i in complete])
rng = np.random.default_rng(0); B = 2000
draws = rng.integers(0, len(vids), (B, len(vids)))
# per-draw weights: number of times each video drawn
W = np.zeros((B, len(vids)))
for b in range(B): W[b] = np.bincount(draws[b], minlength=len(vids))
w_q = W[:, qv]                                  # (B, nq)
def boot(x):                                    # bootstrap distribution of the mean of per-question values x
    return (w_q * x).sum(1) / w_q.sum(1)
def ci(x): d = boot(x); return float(x.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
out = dict(n=len(complete), n_videos=len(vids), coverage=cov, roundtrip_max_diff=mx, acc={}, diffs={}, by_task={})
for k in READ:
    m, lo, hi = ci(C[k]); out['acc'][k] = [round(100 * m, 1), round(100 * lo, 1), round(100 * hi, 1)]
PAIRS = [('main', 'no_store'), ('other_state', 'no_store_other_state'), ('main', 'other_state'), ('no_store', 'no_store_other_state'),
         ('other_store_other_state', 'no_store_other_state'), ('other_store', 'no_store'), ('main', 'other_store'), ('main', 'other_store_other_state'),
         ('other_store_other_state', 'other_store'), ('state_reset', 'no_store_state_reset'), ('main', 'state_reset')]
for a, b in PAIRS:
    d = C[a] - C[b]; m, lo, hi = ci(d)
    out['diffs'][f'{a} - {b}'] = dict(d=round(100 * m, 1), lo=round(100 * lo, 1), hi=round(100 * hi, 1), only_a=int(((C[a] == 1) & (C[b] == 0)).sum()), only_b=int(((C[a] == 0) & (C[b] == 1)).sum()))
# pre-registered verdict: ratio = (other_state - no_store_other_state) / (main - no_store); CI from the same video draws
g_other = C['other_state'] - C['no_store_other_state']; g_own = C['main'] - C['no_store']
bo, bw = boot(g_other), boot(g_own); ratio = g_other.mean() / g_own.mean(); br = bo / bw
out['verdict'] = dict(gain_other_state=round(100 * g_other.mean(), 1), gain_own_state=round(100 * g_own.mean(), 1), ratio=round(float(ratio), 3),
                      ratio_lo=round(float(np.percentile(br, 2.5)), 3), ratio_hi=round(float(np.percentile(br, 97.5)), 3),
                      p_ratio_ge_070=round(float((br >= 0.7).mean()), 3), p_ratio_le_030=round(float((br <= 0.3).mean()), 3),
                      call=('coupling not supported (card 5 closed)' if ratio >= 0.7 else ('coupling supported' if ratio <= 0.3 else 'partial')))
# secondary: gain under zeroed state
g0 = C['state_reset'] - C['no_store_state_reset']; out['verdict']['gain_zero_state'] = round(100 * g0.mean(), 1); out['verdict']['ratio_zero_state'] = round(float(g0.mean() / g_own.mean()), 3)
# per task type
tasks = sorted({meta[i][1] for i in complete})
for t in tasks:
    m = np.array([meta[i][1] == t for i in complete])
    row = dict(n=int(m.sum()))
    for k in ['main', 'no_store', 'other_state', 'no_store_other_state', 'other_store', 'other_store_other_state', 'state_reset', 'no_store_state_reset']: row[k] = round(100 * C[k][m].mean(), 1)
    row['gain_own'] = round(100 * g_own[m].mean(), 1); row['gain_other'] = round(100 * g_other[m].mean(), 1)
    out['by_task'][t] = row
# per video gains (for heterogeneity)
pv = {}
for v in vids:
    m = qv == vix[v]; pv[v] = dict(n=int(m.sum()), gain_own=round(100 * g_own[m].mean(), 1), gain_other=round(100 * g_other[m].mean(), 1),
                                   donor=R[[i for i in complete if meta[i][0] == v][0]]['other_state']['state_donor'])
out['per_video'] = pv
# mean option margins / entropy check (same questions)
def ent(k):
    L = [np.array(R[i][k]['logits']) for i in complete]; e = []
    for l in L: p = np.exp(l - l.max()); p /= p.sum(); e.append(float(-(p * np.log(p + 1e-12)).sum()))
    return round(float(np.mean(e)), 3)
out['entropy'] = {k: ent(k) for k in READ}
json.dump(out, open(OUTF, 'w'), indent=1, ensure_ascii=False)
print(json.dumps({k: out[k] for k in ['acc', 'diffs', 'verdict', 'entropy']}, indent=1, ensure_ascii=False))
print(json.dumps(out['by_task'], ensure_ascii=False))
