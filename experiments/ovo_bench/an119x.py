"""ovo-119: distance vs merging on LVBench (results/r119/eval/POS_lvb.jsonl from m119x.py). All rows from one job. Counts in the original option
order and order-averaged; 95% intervals by bootstrap over the 20 videos (5,000 multinomial draws)."""
import json, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r119'; L = []; P = L.append
rows = [json.loads(l) for l in open(f'{R}/eval/POS_lvb.jsonl')]; Q = [r for r in rows if r['kind'] == 'q']; meta = [r for r in rows if r['kind'] == 'meta'][0]
def right(r, w, avg):
    if not avg: return int(int(np.argmax(r['lg'][f'{w}@o0'])) == r['gt'])
    s = np.zeros(4)
    for k in range(4):
        sc = r['lg'][f'{w}@o{k}']
        for p in range(4): s[(p + k) % 4] += sc[p]
    return int(int(np.argmax(s)) == r['gt'])
cls = sorted({r['video'] for r in Q}); cl = np.array([cls.index(r['video']) for r in Q]); NS = len(cls); W = np.random.default_rng(119).multinomial(NS, [1 / NS] * NS, size=5000)
def est(v, m): v = np.asarray(v, float) * m; b = W @ np.bincount(cl, weights=v, minlength=NS); lo, hi = np.percentile(b, [2.5, 97.5]); return v.sum(), lo, hi
f3 = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
P('# ovo-119 LVBench：证据段“单独写在最前”120 与“留在原位的证据组”100 之间差在哪（an119x.py 输出；冻结读法之后加的；同一个作业 ' + str(meta['job']) + '）'); P('')
P('读法：a = 证据片段不合并、写在最前的槽位、问题紧跟其后；b = 同样的片段留在原槽位、问题排在全部槽位之后（只改距离）；c = 证据所在的组（51 组规则，组内键值平均）搬到最前的槽位、问题紧跟其后（只改合并）；d = 证据所在的组留在原槽位、问题排在全部槽位之后；b2 / d2 = 同 b / d，但问题紧跟在最后一个留下的槽位之后。'); P('')
SUB = [('全部题', np.ones(len(Q))), ('证据不超过 8 段的题（a、b 用到全部证据段）', np.array([r['n_ev_segs'] <= 8 for r in Q], float)), ('证据所在的组都只含 1 段', np.array([r['max_group'] == 1 for r in Q], float)), ('证据所在的组里有含多段的', np.array([r['max_group'] > 1 for r in Q], float)),
       ('证据盖住全部 51 组的题', np.array([r['n_ev_groups'] >= 51 for r in Q], float))]
for avg in (True, False):
    c = {w: np.array([right(r, w, avg) for r in Q]) for w in ('none', 'a', 'b', 'c', 'd', 'b2', 'd2')}
    P(f"## {'4 种选项顺序平均后' if avg else '原选项顺序'}"); P('')
    P('| 哪些题 | 题数 | 只给问题 | a | b | c | d | b2 | d2 | a − b（距离的代价）[95% 区间] | a − c（合并的代价）[95% 区间] | a − d [95% 区间] | c − d（合并后再加距离）[95% 区间] | b − d（原位上再合并）[95% 区间] | b2 − b [95% 区间] | d2 − d [95% 区间] |'); P('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for nm, m in SUB:
        P(f"| {nm} | {int(m.sum())} | " + ' | '.join(str(int((c[w] * m).sum())) for w in ('none', 'a', 'b', 'c', 'd', 'b2', 'd2')) + f" | {f3(est(c['a'] - c['b'], m))} | {f3(est(c['a'] - c['c'], m))} | {f3(est(c['a'] - c['d'], m))} | {f3(est(c['c'] - c['d'], m))} | {f3(est(c['b'] - c['d'], m))} | {f3(est(c['b2'] - c['b'], m))} | {f3(est(c['d2'] - c['d'], m))} |")
    P('')
P(f"（314 题、20 个视频；证据片段数超过 8 而 a、b 只取 8 段的题 {sum(int(r['n_ev_segs'] > 8) for r in Q)} 道；c 里为了把组搬到最前另外写的片段 {meta['extra_writes']} 次；问题到最后一个证据片段的槽位距离（T − 最后一个证据片段的序号 − 1）中位数 {int(np.median([r['T'] - r['last_seg'] - 1 for r in Q]))}、最大 {max(r['T'] - r['last_seg'] - 1 for r in Q)}；作业 {meta['job']}，{meta['gpu']}，{meta['sec']} 秒。）"); P('')
open(f'{R}/an119x_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
