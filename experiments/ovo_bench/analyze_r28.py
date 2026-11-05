"""Analysis for ovo-28 (ovo_stream28.py, results/r28): accuracy per state arm, paired differences with 95% CI (bootstrap over videos,
2,000 draws, seed 0), by evidence age, per-question correct-set overlap, consistency checks (end_state vs main_stream; main_stream vs ovo-08 main),
optional state distances (--states), and the pre-registered verdict.
Usage: python analyze_r28.py results/r28 [--states]"""
import os, sys, json, glob, collections
import numpy as np
D = sys.argv[1].rstrip('/'); STATES = '--states' in sys.argv
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
A = collections.defaultdict(dict); MS = {}
for f in sorted(glob.glob(D + '/answer_p*.jsonl')):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r.get('kind') == 'q': A[r['id']][r['reading']] = r
for f in sorted(glob.glob(D + '/stream_p*.jsonl')):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r.get('kind') == 'q' and r['reading'] == 'main_stream': MS[r['id']] = r
O8 = {}
for f in sorted(glob.glob(B + '/results/lvb_stateswap/stateswap_store_use_M8192_p*.jsonl')):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r.get('kind') == 'q' and r.get('reading') == 'main': O8[r['id']] = r
ARMS = ['end_state', 'oracle', 'grid_after', 'other_video_same_fraction', 'own_wrong_time', 'other_video_end']
NAME = dict(end_state='(1) end state', oracle='(2) oracle snapshot ev_b+10s', grid_after='(3) first 5-min grid after evidence',
            other_video_same_fraction='(4) other video, same time fraction', own_wrong_time='(5) own snapshot >=10 min from evidence', other_video_end='(6) other video end state')
CORE = ARMS[:4] + ['other_video_end']
ids = sorted(i for i in A if all(k in A[i] for k in CORE))
vids = sorted({A[i]['end_state']['video'] for i in ids}); vix = {v: j for j, v in enumerate(vids)}
print('questions with core arms', len(ids), 'videos', len(vids), '; own_wrong_time present', sum('own_wrong_time' in A[i] for i in ids))
print('gpus answer', dict(collections.Counter(A[i]['end_state']['gpu'] for i in ids)), 'stream', dict(collections.Counter(MS[i]['gpu'] for i in ids if i in MS)))
out = dict(n=len(ids), n_videos=len(vids), checks={}, acc={}, diffs={}, by_age={}, overlap={})
# checks
d_es = [max(abs(a - b) for a, b in zip(A[i]['end_state']['logits'], MS[i]['logits'])) for i in ids if i in MS]
agree_es = np.mean([A[i]['end_state']['pred'] == MS[i]['pred'] for i in ids if i in MS])
same_gpu = [i for i in ids if i in MS and A[i]['end_state']['gpu'] == MS[i]['gpu']]
d_es_same = [max(abs(a - b) for a, b in zip(A[i]['end_state']['logits'], MS[i]['logits'])) for i in same_gpu]
c8 = [i for i in ids if i in MS and i in O8]
d8 = [max(abs(a - b) for a, b in zip(O8[i]['logits'], MS[i]['logits'])) for i in c8]
agree8 = np.mean([O8[i]['pred'] == MS[i]['pred'] for i in c8]) if c8 else None
same8 = [i for i in c8 if O8[i].get('gpu') == MS[i]['gpu']]
d8s = [max(abs(a - b) for a, b in zip(O8[i]['logits'], MS[i]['logits'])) for i in same8]
out['checks'] = dict(end_vs_mainstream_maxdiff=max(d_es) if d_es else None, end_vs_mainstream_pred_agree=float(agree_es), end_vs_mainstream_maxdiff_same_gpu=max(d_es_same) if d_es_same else None,
                     n_same_gpu=len(same_gpu), mainstream_vs_ovo08_n=len(c8), mainstream_vs_ovo08_maxdiff=max(d8) if d8 else None,
                     mainstream_vs_ovo08_median_diff=float(np.median(d8)) if d8 else None, mainstream_vs_ovo08_pred_agree=float(agree8) if agree8 is not None else None,
                     mainstream_vs_ovo08_same_gpu_n=len(same8), mainstream_vs_ovo08_same_gpu_maxdiff=max(d8s) if d8s else None,
                     acc_mainstream=float(np.mean([MS[i]['correct'] for i in c8])) if c8 else None, acc_ovo08_main=float(np.mean([O8[i]['correct'] for i in c8])) if c8 else None,
                     oracle_is_end=int(sum(A[i]['oracle']['state_k'] == A[i]['end_state']['state_k'] for i in ids)),
                     grid_is_end=int(sum(A[i]['grid_after']['state_k'] == A[i]['end_state']['state_k'] for i in ids)))
print('checks', json.dumps(out['checks']))
rng = np.random.default_rng(0); NB = 2000
draws = rng.integers(0, len(vids), (NB, len(vids))); W = np.stack([np.bincount(d, minlength=len(vids)) for d in draws]).astype(float)
def ci(sel, x):
    qv = np.array([vix[A[i]['end_state']['video']] for i in sel]); x = np.asarray(x, float)
    if len(sel) == 0: return dict(n=0)
    w = W[:, qv]; bd = (w * x).sum(1) / np.maximum(w.sum(1), 1e-9); bd = bd[w.sum(1) > 0]
    return dict(n=len(sel), n_videos=len(set(qv)), mean=round(100 * float(x.mean()), 2), lo=round(100 * float(np.percentile(bd, 2.5)), 2), hi=round(100 * float(np.percentile(bd, 97.5)), 2))
cor = lambda i, k: A[i][k]['correct']
for k in ARMS:
    sel = [i for i in ids if k in A[i]]; out['acc'][k] = ci(sel, [cor(i, k) for i in sel])
    print('acc %-45s n=%3d  %.1f [%.1f, %.1f]' % (NAME[k], out['acc'][k]['n'], out['acc'][k]['mean'], out['acc'][k]['lo'], out['acc'][k]['hi']))
PAIRS = [('oracle', 'end_state'), ('oracle', 'other_video_same_fraction'), ('grid_after', 'end_state'), ('own_wrong_time', 'end_state'),
         ('other_video_same_fraction', 'end_state'), ('other_video_end', 'end_state'), ('oracle', 'own_wrong_time'), ('other_video_same_fraction', 'other_video_end')]
def pair(sel, a, b): sel = [i for i in sel if a in A[i] and b in A[i]]; return ci(sel, [cor(i, a) - cor(i, b) for i in sel])
for a, b in PAIRS:
    out['diffs'][f'{a} - {b}'] = r = pair(ids, a, b)
    print('diff %-34s - %-28s n=%3d  %+.1f [%+.1f, %+.1f]' % (a, b, r['n'], r['mean'], r['lo'], r['hi']))
ne = [i for i in ids if A[i]['oracle']['state_k'] != A[i]['end_state']['state_k']]
out['diffs_oracle_not_end'] = {f'{a} - {b}': pair(ne, a, b) for a, b in PAIRS[:4]}
print('oracle != end subset', {k: (v['n'], v['mean'], v['lo'], v['hi']) for k, v in out['diffs_oracle_not_end'].items()})
BINS = [(0, 60), (60, 300), (300, 900), (900, 1800), (1800, 3600), (3600, 1e9)]
for lo, hi in BINS:
    sel = [i for i in ids if lo <= A[i]['end_state']['age'] < hi]; key = f'{lo}-{hi if hi < 1e8 else "inf"}s'
    out['by_age'][key] = dict(n=len(sel), acc={k: ci([i for i in sel if k in A[i]], [cor(i, k) for i in sel if k in A[i]]).get('mean') for k in ARMS},
                              **{f'{a} - {b}': pair(sel, a, b) for a, b in PAIRS[:5]})
    r = out['by_age'][key]
    print('age %-12s n=%3d ' % (key, len(sel)) + '  '.join('%s %+.1f[%+.1f,%+.1f]' % (k.split(' - ')[0][:6] + '-' + k.split(' - ')[1][:6], r[k]['mean'], r[k]['lo'], r[k]['hi']) for k in r if ' - ' in k and r[k].get('n')))
for a, b in [('oracle', 'end_state'), ('oracle', 'other_video_same_fraction'), ('grid_after', 'end_state')]:
    sa = {i for i in ids if cor(i, a)}; sb = {i for i in ids if cor(i, b)}
    out['overlap'][f'{a} vs {b}'] = dict(both=len(sa & sb), only_a=len(sa - sb), only_b=len(sb - sa), neither=len(ids) - len(sa | sb),
                                          kept_share_of_b=round(len(sa & sb) / max(1, len(sb)), 3))
    print('overlap', a, 'vs', b, out['overlap'][f'{a} vs {b}'])
# gold-option probability and entropy per arm
def sm(l): l = np.asarray(l, float); p = np.exp(l - l.max()); return p / p.sum()
out['gold_prob'] = {k: round(float(np.mean([sm(A[i][k]['logits'])[A[i][k]['gt']] for i in ids if k in A[i]])), 4) for k in ARMS}
out['entropy'] = {k: round(float(np.mean([-(sm(A[i][k]['logits']) * np.log(sm(A[i][k]['logits']) + 1e-12)).sum() for i in ids if k in A[i]])), 4) for k in ARMS}
print('gold prob', out['gold_prob']); print('entropy', out['entropy'])
# per task
tasks = sorted({A[i]['end_state']['task'] for i in ids})
out['by_task'] = {t: dict(n=len([i for i in ids if A[i]['end_state']['task'] == t]), **{f'{a} - {b}': pair([i for i in ids if A[i]['end_state']['task'] == t], a, b)['mean'] for a, b in PAIRS[:2]}) for t in tasks}
print('by task', json.dumps(out['by_task']))
if STATES:   # relative state distances (mean over 24 layers of ||S_x - S_ref||_F / ||S_ref||_F), recurrent state only
    import torch
    SC = {}
    def st(v, k):
        if (v, k) not in SC:
            if len(SC) > 30: SC.clear()
            SC[(v, k)] = torch.load(f'{D}/snaps/{v}/s{k}.pt', weights_only=False)
        return SC[(v, k)]
    def rd(x, y): return float(np.mean([float((x[i][0].float() - y[i][0].float()).norm() / y[i][0].float().norm().clamp_min(1e-12)) for i in y]))
    dist = collections.defaultdict(list); rows = []
    for i in sorted(ids, key=lambda i: (A[i]['end_state']['video'], i)):
        r = A[i]; v = r['end_state']['video']; o = st(v, r['oracle']['state_k'])
        row = dict(id=i, age=r['end_state']['age'], oracle_vs_end=rd(st(v, r['end_state']['state_k']), o), donor_vs_oracle=rd(st(r['oracle']['donor'], r['other_video_same_fraction']['state_k']), o),
                   grid_vs_oracle=rd(st(v, r['grid_after']['state_k']), o), flip_oracle_end=cor(i, 'oracle') - cor(i, 'end_state'))
        if 'own_wrong_time' in r: row['wrong_vs_oracle'] = rd(st(v, r['own_wrong_time']['state_k']), o)
        rows.append(row)
    out['state_dist'] = {k: round(float(np.median([x[k] for x in rows if k in x])), 4) for k in ['oracle_vs_end', 'donor_vs_oracle', 'grid_vs_oracle', 'wrong_vs_oracle']}
    gl = [x['grid_vs_oracle'] for x in rows]; ag = [x['age'] for x in rows]
    out['state_dist_by_age'] = {f'{lo}-{hi}': round(float(np.median([x['oracle_vs_end'] for x in rows if lo <= x['age'] < hi] or [np.nan])), 4) for lo, hi in BINS}
    json.dump(rows, open(D + '_state_dist.json', 'w'))
    print('state distances (median)', out['state_dist']); print('oracle vs end by age', out['state_dist_by_age'])
k1 = out['diffs']['oracle - end_state']['mean']; k2 = out['diffs']['oracle - other_video_same_fraction']['mean']
out['verdict'] = dict(kill_oracle_minus_end=bool(k1 < 2.0), kill_oracle_minus_other=bool(k2 < 2.0), killed=bool(k1 < 2.0 or k2 < 2.0))
print('VERDICT', out['verdict'])
json.dump(out, open(D + '_summary.json', 'w'), indent=1)
