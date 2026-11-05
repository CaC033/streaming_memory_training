# ovo-34 exploratory (post hoc, NOT pre-registered): is the per-2-s probe informative at other thresholds?
import json, glob, sys, numpy as np
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench')
from rc34_lines import *
D = sys.argv[1]; DET = {}; ANS = {}
for f in glob.glob(D + '/det/p*.jsonl'):
    for l in open(f): r = json.loads(l); DET[r['id']] = r
for f in glob.glob(D + '/ans/p*.jsonl'):
    for l in open(f): r = json.loads(l); ANS[r['id']] = r
CT = ('count_repeated_over_time', 'count_semantic_units')
for g in (('D1', 'D2'), ('right',)):
    s = [r for r in ANS.values() if r['grp'] in g and r['kind'] in CT and r['gt_num'] is not None]
    mx = [max(DET[r['id']]['val']) for r in s]
    print('+'.join(g), 'n', len(s), 'max P(yes) per question: median %.3f, share with max>=0.5: %.2f' % (np.median(mx), np.mean(np.array(mx) >= 0.5)))
    for thr in (0.5, 0.3, 0.1, 0.05, 0.02, 0.01):
        e = np.array([len(occurrences(DET[r['id']], thr=thr)) - r['gt_num'] for r in s])
        nb = [nearest_option(len(occurrences(DET[r['id']], thr=thr)), r['opt_nums']) for r in s]
        ok = [n == r['gt'] for n, r in zip(nb, s) if n is not None]
        print('   thr %.2f exact %.0f%%  within1 %.0f%%  median err %+.0f  nearest-option right %d/%d' % (thr, 100 * np.mean(e == 0), 100 * np.mean(abs(e) <= 1), np.median(e), sum(ok), len(ok)))
for r in [r for r in ANS.values() if r['grp'] in ('D1', 'D2') and r['kind'] in CT][:21]:
    d = DET[r['id']]; v = np.array(d['val'])
    print(r['id'], r['grp'], r['kind'][:12], 'gt', r['gt_num'], 'count', r['count'], 'nwin', len(v), 'max %.2f' % v.max(), 'top5', np.round(np.sort(v)[-5:], 2).tolist(), repr(d['X'])[:80])
