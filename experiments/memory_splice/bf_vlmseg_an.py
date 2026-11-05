"""Compare video-model segmentation with Breakfast ground truth (1 s grid). Grouping (ARI, recurrence counted via action names), boundaries (F1 at +-2/5 s),
16 s chunk-level ARI (chunks whose majority GT action covers >= 50%, comparable to the earlier online cosine result), and simple baselines."""
import json, glob, sys, numpy as np
from sklearn.metrics import adjusted_rand_score as ARI
def grid(segs, T, key):
    lab = [None] * T
    for i, s in enumerate(segs):
        for t in range(max(0, int(np.floor(s['start']))), min(T, int(np.ceil(s['end'])))): lab[t] = s[key] if key != 'idx' else i
    return lab
def bounds(lab):
    return [t for t in range(1, len(lab)) if lab[t] != lab[t - 1]]
def f1(pb, gb, tol):
    if not gb and not pb: return 1.0
    if not gb or not pb: return 0.0
    m = set(); hit = 0
    for b in pb:
        c = [g for g in gb if abs(g - b) <= tol and g not in m]
        if c: m.add(min(c, key=lambda g: abs(g - b))); hit += 1
    P = hit / len(pb); R = hit / len(gb); return 0 if P + R == 0 else 2 * P * R / (P + R)
def norm(a): return ' '.join(a.replace('_', ' ').split())
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f)]; M = {k: [] for k in ['ari_name', 'ari_seg', 'ari_uniform', 'f1_2', 'f1_5', 'f1_2_uniform', 'f1_5_uniform', 'chunk_ari', 'coverage', 'n_pred', 'n_gt', 'recur_pred', 'recur_gt']}
    for r in R:
        T = int(np.floor(r['dur'])); g = grid(r['gt'], T, 'action'); ok = [t for t in range(T) if g[t] is not None]
        p_name = grid([dict(s, action=norm(s['action'])) for s in r['pred']], T, 'action'); p_idx = grid(r['pred'], T, 'idx')
        cov = np.mean([p_name[t] is not None for t in ok]) if ok else 0; M['coverage'].append(cov)
        pn = [p_name[t] if p_name[t] is not None else '__none__' for t in ok]; pi = [p_idx[t] if p_idx[t] is not None else -1 for t in ok]; gg = [g[t] for t in ok]
        M['ari_name'].append(ARI(gg, pn)); M['ari_seg'].append(ARI(gg, pi))
        k = max(1, len(r['pred'])); un = [min(k - 1, int(t * k / T)) for t in ok]; M['ari_uniform'].append(ARI(gg, un))
        gb = bounds(g); pb = bounds(p_idx)
        M['f1_2'].append(f1(pb, gb, 2)); M['f1_5'].append(f1(pb, gb, 5))
        ub = bounds([min(k - 1, int(t * k / T)) for t in range(T)]); M['f1_2_uniform'].append(f1(ub, gb, 2)); M['f1_5_uniform'].append(f1(ub, gb, 5))
        cg, cp = [], []
        for c0 in range(0, T, 16):
            gs = [g[t] for t in range(c0, min(T, c0 + 16)) if g[t] is not None]
            if not gs: continue
            top = max(set(gs), key=gs.count)
            if gs.count(top) / max(1, len(range(c0, min(T, c0 + 16)))) < 0.5: continue
            ps = [p_name[t] or '__none__' for t in range(c0, min(T, c0 + 16))]; cg.append(top); cp.append(max(set(ps), key=ps.count))
        if len(cg) > 1: M['chunk_ari'].append(ARI(cg, cp))
        M['n_pred'].append(len(r['pred'])); M['n_gt'].append(len(r['gt']))
        names = [norm(s['action']) for s in r['pred']]; M['recur_pred'].append(len(names) - len(set(names)))
        gn = [s['action'] for s in r['gt']]; M['recur_gt'].append(len(gn) - len(set(gn)))
    print(f'== {f}: videos {len(R)}, mean seconds per video {np.mean([r["sec"] for r in R]):.1f}, mean prompt tokens {np.mean([r["n_tokens"] for r in R]):.0f}')
    print('   1 s grid ARI, grouping by action name (recurrence counts): %.3f | by segment index: %.3f | uniform split with same count: %.3f' % (np.mean(M['ari_name']), np.mean(M['ari_seg']), np.mean(M['ari_uniform'])))
    print('   boundary F1 +-2 s %.3f (uniform %.3f) | +-5 s %.3f (uniform %.3f)' % (np.mean(M['f1_2']), np.mean(M['f1_2_uniform']), np.mean(M['f1_5']), np.mean(M['f1_5_uniform'])))
    print('   16 s chunk ARI (chunks with a >=50%% majority action): %.3f over %d videos' % (np.mean(M['chunk_ari']), len(M['chunk_ari'])))
    print('   segments per video: predicted %.1f, ground truth %.1f | repeated action names: predicted %.2f, ground truth %.2f | time covered %.3f' % (
        np.mean(M['n_pred']), np.mean(M['n_gt']), np.mean(M['recur_pred']), np.mean(M['recur_gt']), np.mean(M['coverage'])))
    print('   example:', R[0]['video'], '| pred:', [(s['start'], s['end'], s['action']) for s in R[0]['pred']][:8], '| gt:', [(round(s['start']), round(s['end']), s['action']) for s in R[0]['gt']])
