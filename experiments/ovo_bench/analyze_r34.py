"""ovo-34 analysis (pre-registered in reports/_34_PREREG_counting_recognise_vs_accumulate.md).
Usage: python3 analyze_r34.py results/r34   (reads det/ and ans/)"""
import json, glob, sys, collections, numpy as np
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench')
from rc_stats import *
from rc34_lines import *
D = sys.argv[1]
DET = {}; ANS = {}
for f in sorted(glob.glob(D + '/det/p*.jsonl')):
    for l in open(f): r = json.loads(l); DET.setdefault(r['id'], r)
for f in sorted(glob.glob(D + '/ans/p*.jsonl')):
    for l in open(f): r = json.loads(l); ANS.setdefault(r['id'], r)
CT = ('count_repeated_over_time', 'count_semantic_units'); ORD = 'ordinal_nth'; SM = 'count_same_moment'
rows = []
for i, r in ANS.items():
    o = dict(id=i, video=r['video'], grp=r['grp'], kind=r['kind'], clip=r['clip'], count=r['count'], gt_num=r['gt_num'], X=r['X'])
    for k in ('a', 'c', 'd', 'e'):
        o[k] = (int(np.argmax(r['res'][k])) == r['gt']) if k in r['res'] else None
        o[k + '_m'] = (r['res'][k][r['gt']] - max(v for j, v in enumerate(r['res'][k]) if j != r['gt'])) if k in r['res'] else None
    nb = nearest_option(r['count'], r['opt_nums']) if r['kind'] != ORD else None
    o['b'] = (nb == r['gt']) if nb is not None else None
    eb = None
    if r['kind'] != ORD:
        dn = DET[r['donor']]; nd = count_of(dn); ne = nearest_option(nd, r['opt_nums']); eb = (ne == r['gt']) if ne is not None else None
    o['b_donor'] = eb               # donor count -> nearest option: the no-model counterpart of (e)
    rows.append(o)
print('answered', len(rows), collections.Counter((o['grp'], o['kind']) for o in rows))
def S(grps, kinds): return [o for o in rows if o['grp'] in grps and o['kind'] in kinds]
SETS = [('主集合：难题一+难题二，跨时间计数+问第几次', ('D1', 'D2'), CT + (ORD,)), ('其中计数部分', ('D1', 'D2'), CT), ('其中问第几次', ('D1', 'D2'), (ORD,)),
        ('难题二 主集合题型', ('D2',), CT + (ORD,)), ('难题一 主集合题型', ('D1',), CT + (ORD,)),
        ('答对组（对照）主集合题型', ('right',), CT + (ORD,)), ('答对组 计数部分', ('right',), CT),
        ('同一时刻计数：难题一+难题二', ('D1', 'D2'), (SM,)), ('同一时刻计数：答对组', ('right',), (SM,))]
for name, g, k in SETS:
    s = S(g, k); print(f'\n## {name}（{len(s)} 题）')
    if not s: continue
    acc = {c: [o[c] for o in s if o[c] is not None] for c in 'abcde'}
    print('   正确率：' + '，'.join(f"({c}) {100*np.mean(v):.1f}% (n={len(v)})" for c, v in acc.items() if v))
    for A, B in [('a', 'd'), ('e', 'c'), ('a', 'c'), ('a', 'e'), ('e', 'b'), ('a', 'b')]:
        ss = [o for o in s if o[A] is not None and o[B] is not None]
        if not ss: continue
        x = [o[A] for o in ss]; y = [o[B] for o in ss]; v = [o['video'] for o in ss]
        print(f"   ({B}) − ({A}): {fmt_net(boot_net(x, y, v), len(ss))}；{fmt(boot_diff(x, y, v))}；四格 {four(x, y)}")
    ss = [o for o in s if o['b'] is not None and o['b_donor'] is not None]
    if ss: print(f"   不作答的对照：别的题检测次数→最近选项 正确 {sum(o['b_donor'] for o in ss)}/{len(ss)}，本题检测次数→最近选项 {sum(o['b'] for o in ss)}/{len(ss)}")
print('\n## 检测次数与正确次数（只看能从正确选项读出数字的题）')
for name, kinds in [('跨时间计数', CT), ('同一时刻计数', (SM,))]:
    for g in (('D1', 'D2'), ('right',)):
        s = [o for o in S(g, kinds) if o['gt_num'] is not None]
        if not s: continue
        e = np.array([o['count'] - o['gt_num'] for o in s])
        print(f"   {name} {'+'.join(g)} n={len(s)}: 完全相等 {100*np.mean(e==0):.1f}%，差≤1 {100*np.mean(abs(e)<=1):.1f}%，多数 {100*np.mean(e>0):.1f}%，少数 {100*np.mean(e<0):.1f}%，有符号误差中位 {np.median(e):+.0f}，检测次数中位 {np.median([o['count'] for o in s]):.0f}，正确次数中位 {np.median([o['gt_num'] for o in s]):.0f}" + ('，暂定' if len(s) < 30 else ''))
print('\n## 检测阳性比例（跨时间题型，P(是)≥0.5 的 2 秒段占比）')
for g in (('D1', 'D2'), ('right',)):
    s = [DET[o['id']] for o in S(g, CT + (ORD,))]
    if s: print('   ' + '+'.join(g), 'n=%d 中位 %.1f%%，四分位 %s' % (len(s), 100 * np.median([np.mean(np.array(d['val']) >= THR) for d in s]), np.round(100 * np.percentile([np.mean(np.array(d['val']) >= THR) for d in s], [25, 75]), 1).tolist()))
print('\n## 各题型（难题一+难题二 / 答对组）')
for k in CT + (ORD, SM):
    for g in (('D1', 'D2'), ('right',)):
        s = S(g, (k,))
        if s: print(f"   {k} {'+'.join(g)} n={len(s)}: " + '，'.join(f"({c}) {sum(o[c] for o in s if o[c] is not None)}/{sum(o[c] is not None for o in s)}" for c in 'abcde'))
json.dump(rows, open(D + '/analysis_rows_r34.json', 'w'))
