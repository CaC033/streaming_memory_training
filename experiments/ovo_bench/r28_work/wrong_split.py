"""ovo-28 descriptive (not pre-registered): own wrong-time snapshot split by whether it lies before the evidence start or after the evidence end."""
import json, collections, numpy as np
A = collections.defaultdict(dict)
for l in open('results/r28/answer_p0.jsonl'):
    r = json.loads(l); A[r['id']][r['reading']] = r
ids = [i for i in A if 'own_wrong_time' in A[i]]
vids = sorted({A[i]['end_state']['video'] for i in ids}); vix = {v: j for j, v in enumerate(vids)}
rng = np.random.default_rng(0); W = np.stack([np.bincount(d, minlength=len(vids)) for d in rng.integers(0, len(vids), (2000, len(vids)))]).astype(float)
def ci(sel, a, b):
    x = np.array([A[i][a]['correct'] - A[i][b]['correct'] for i in sel], float); qv = np.array([vix[A[i]['end_state']['video']] for i in sel])
    w = W[:, qv]; ok = w.sum(1) > 0; bd = (w[ok] * x).sum(1) / w[ok].sum(1)
    return 'n=%d v=%d %+.1f [%+.1f, %+.1f]' % (len(sel), len(set(qv)), 100 * x.mean(), 100 * np.percentile(bd, 2.5), 100 * np.percentile(bd, 97.5))
bef = [i for i in ids if A[i]['own_wrong_time']['state_t'] <= A[i]['end_state']['ev_a']]
aft = [i for i in ids if A[i]['own_wrong_time']['state_t'] >= A[i]['end_state']['ev_b']]
out = {}
for nm, s in [('before evidence', bef), ('after evidence', aft)]:
    for a, b in [('own_wrong_time', 'end_state'), ('oracle', 'own_wrong_time')]:
        out[f'{nm}: {a} - {b}'] = ci(s, a, b); print(nm, a, '-', b, out[f'{nm}: {a} - {b}'])
gap = [A[i]['end_state']['ev_a'] - A[i]['own_wrong_time']['state_t'] for i in bef]
print('before: median gap to evidence start (s)', np.median(gap), ' after: median gap after evidence end (s)', np.median([A[i]['own_wrong_time']['state_t'] - A[i]['end_state']['ev_b'] for i in aft]))
json.dump(out, open('results/r28/wrong_time_split.json', 'w'), indent=1)
