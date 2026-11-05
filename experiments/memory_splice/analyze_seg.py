"""Analysis for lvb_seg.py (experiment A) and lvb_full.py (stage 4). Usage: python analyze_seg.py results/lvb_seg [baseline condition]"""
import sys, json, glob, csv, numpy as np
from collections import defaultdict
d = sys.argv[1]; BASE = sys.argv[2] if len(sys.argv) > 2 else 'fixed chunks, later-use'
R = {}; V = {}
for f in sorted(glob.glob(f'{d}/part*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        if x['kind'] == 'q': R.setdefault(x['uid'], x)
        else: V.setdefault(x['video'], x)
R = list(R.values()); vids = sorted({r['video'] for r in R}); print('questions', len(R), 'videos', len(vids))
conds = list(dict.fromkeys(k for r in R for k in r['res'])); L = 'ABCD'
C = {c: np.array([L[int(np.argmax(r['res'][c]))] == r['answer'] if c in r['res'] else np.nan for r in R], float) for c in conds}
vid = np.array([r['video'] for r in R]); idx = {v: np.where(vid == v)[0] for v in vids}; rng = np.random.default_rng(0)
far = np.array([r['duration'] - r['b'] >= 600 for r in R]); evv = np.array([r.get('ev_evicted', 0) > 0 for r in R])
def boot(a, b, m):
    dd = C[a] - C[b]; ok = m & ~np.isnan(dd); bs = []
    for _ in range(3000):
        ii = np.concatenate([idx[v] for v in rng.choice(vids, len(vids))]); ii = ii[ok[ii]]; bs.append(dd[ii].mean())
    return dd[ok].mean(), *np.percentile(bs, [2.5, 97.5])
rows = []
print(f'{"condition":62s} {"all":>6s} {"ev>=10min":>9s}  minus "{BASE}" (video bootstrap)')
for c in conds:
    a1 = np.nanmean(C[c]); a2 = np.nanmean(C[c][far])
    e, lo, hi = boot(c, BASE, np.ones(len(R), bool)) if c != BASE else (0, 0, 0)
    tok = np.mean([r['diag'][c]['n'] for r in R if c in r.get('diag', {})]) if any(c in r.get('diag', {}) for r in R) else float('nan')
    evt = np.mean([r['diag'][c].get('ev_tokens', np.nan) for r in R if c in r.get('diag', {})]) if any(c in r.get('diag', {}) for r in R) else float('nan')
    print(f'{c:62s} {a1:6.3f} {a2:9.3f}  {e:+.3f} [{lo:+.3f}, {hi:+.3f}]  tokens {tok:6.0f} evidence tokens {evt:5.1f}')
    rows.append(dict(condition=c, accuracy=round(a1, 4), accuracy_evidence_10min_before_end=round(a2, 4), minus_baseline=round(e, 4), lo=round(lo, 4), hi=round(hi, 4), mean_tokens=round(tok, 1), mean_evidence_tokens=round(evt, 2)))
print('== segmentation diagnostics')
seg_keys = sorted({k for r in R for k, v in r.get('diag', {}).items() if isinstance(v, dict) and 'ev_segments' in v})
for k in seg_keys:
    ds = [r['diag'][k] for r in R if k in r['diag'] and r['diag'][k]['ev_segments'] > 0]
    print(f'  {k:30s} segments per video {np.mean([x["n_segments"] for x in ds]):6.1f}  evidence segments per question {np.mean([x["ev_segments"] for x in ds]):.2f}  '
          f'evidence segment in top 3 {np.mean([x["ev_in_top3"] for x in ds]):.3f}  evidence chunk recall via top-3 segments {np.mean([x["ev_chunk_recall_top3"] for x in ds]):.3f}')
    rows.append(dict(condition='diag: ' + k, accuracy=np.nan, mean_tokens=np.mean([x['n_segments'] for x in ds]), mean_evidence_tokens=np.mean([x['ev_in_top3'] for x in ds])))
with open(f'{d}_summary.csv', 'w') as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('video timing: median stream s', np.median([v['sec_stream'] for v in V.values()]), 'median q s', np.median([v['sec_q'] for v in V.values()]))
