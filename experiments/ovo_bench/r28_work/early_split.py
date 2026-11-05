"""ovo-28 descriptive (not pre-registered): is the cost of the own before-evidence snapshot an early-in-stream effect? Compare snapshots by the
relative stream time at which they were taken (state_t / video chunks), for own wrong-time and other-video same-fraction arms."""
import json, collections, numpy as np
A = collections.defaultdict(dict)
for l in open('results/r28/answer_p0.jsonl'):
    r = json.loads(l); A[r['id']][r['reading']] = r
vids = sorted({A[i]['end_state']['video'] for i in A}); vix = {v: j for j, v in enumerate(vids)}
rng = np.random.default_rng(0); W = np.stack([np.bincount(d, minlength=len(vids)) for d in rng.integers(0, len(vids), (2000, len(vids)))]).astype(float)
def ci(sel, a, b):
    if not sel: return 'n=0'
    x = np.array([A[i][a]['correct'] - A[i][b]['correct'] for i in sel], float); qv = np.array([vix[A[i]['end_state']['video']] for i in sel])
    w = W[:, qv]; ok = w.sum(1) > 0; bd = (w[ok] * x).sum(1) / w[ok].sum(1)
    return 'n=%d v=%d %+.1f [%+.1f, %+.1f]' % (len(sel), len(set(qv)), 100 * x.mean(), 100 * np.percentile(bd, 2.5), 100 * np.percentile(bd, 97.5))
chunks = {}
for l in open('results/r28/stream_p0.jsonl'): pass
import glob
for f in glob.glob('results/r28/stream_p*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'video': chunks[r['video']] = r['chunks']
res = {}
for arm in ['own_wrong_time', 'other_video_same_fraction', 'oracle', 'grid_after']:
    for lo, hi in [(0, 1/3), (1/3, 2/3), (2/3, 1.01)]:
        sel = [i for i in A if arm in A[i] and lo <= A[i][arm]['state_t'] / chunks[A[i][arm]['state_video']] < hi]
        res[f'{arm} - end_state, snapshot at stream fraction {lo:.2f}-{min(hi,1):.2f}'] = s = ci(sel, arm, 'end_state'); print(arm, '%.2f-%.2f' % (lo, min(hi, 1)), s)
json.dump(res, open('results/r28/early_split.json', 'w'), indent=1)
