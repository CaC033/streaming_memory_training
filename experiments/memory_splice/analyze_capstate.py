"""Analysis for lvb_capstate.py (ms-55). Uses tools/evalkit.py on the complete lvb1114 set; representation rows summarised separately."""
import sys, json, glob, numpy as np
sys.path.insert(0, '../tools'); from evalkit import Run
R = Run('results/lvb_capstate', 'lvb1114'); R.coverage()
B, O, X, K = 'visual only', 'own captions, state only', 'other-video captions, state only', 'own captions kept in window'
for s in [B, O, X, K]:
    print(f'{s}: store 4096 {R.acc(s + ", store 4096")}, window only {R.acc(s + ", window only")}')
print('\npre-registered (store 4096):')
R.diff(X + ', store 4096', B + ', store 4096', 'no damage: other-video captions - visual only (need >= -0.01)')
R.diff(O + ', store 4096', X + ', store 4096', 'content: own - other-video captions (need >= +0.02)')
R.gain(O + ', store 4096', B + ', store 4096', own=O + ', store 4096', other=X + ', store 4096', need=0.02, label='net: own captions state only - visual only (need >= +0.02)')
print('\nsecondary:')
R.diff(K + ', store 4096', B + ', store 4096', 'captions kept in window - visual only (store)')
R.diff(K + ', store 4096', O + ', store 4096', 'kept in window - state only (store)')
for s in [O, X, K]: R.diff(s + ', window only', B + ', window only', f'{s} - visual only (window only)')
R.diff(O + ', window only', X + ', window only', 'own - other (window only)')
rep = [json.loads(l) for f in glob.glob('results/lvb_capstate/p*.jsonl') for l in open(f) if '"kind": "rep"' in l]
print('\nrepresentation, %d videos:' % len(rep))
for s in [O, X, K]:
    cv = [r['cos_visual_after_insert'][s] for r in rep]; q = np.array([[np.nan if x is None else x for x in r['cos_visual_by_quarter'][s]] for r in rep])
    st = np.array([np.mean(r['cos_deltanet_state'][s]) for r in rep])
    print(f'  {s}: layer-23 visual cosine vs visual-only {np.mean(cv):.3f} (by quarter of the video {np.round(np.nanmean(q, 0), 3).tolist()}); final DeltaNet state cosine {st.mean():.3f}')
print('  mean caption tokens per chunk:', {s: round(float(np.mean([r['mean_caption_tokens'][s] for r in rep])), 1) for s in [O, X]})
