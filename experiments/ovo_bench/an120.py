"""ovo-120 summary (the report copies these tables). Input: results/r120/eval/W60_lvb.jsonl (m120.py; every row from ONE job) and
results/r120/proj_stats.json. Counts in the original option order and order-averaged (each original option's score averaged over the 4 cyclic
orders); 95% intervals: bootstrap over the 20 videos, 5,000 multinomial draws."""
import json, numpy as np, collections
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r120'; L = []; P = L.append
rows = [json.loads(l) for l in open(f'{R}/eval/W60_lvb.jsonl')]; Q = [r for r in rows if r['kind'] == 'q']; meta = [r for r in rows if r['kind'] == 'meta'][0]
def right(r, w, avg):
    if not avg: return int(int(np.argmax(r['lg'][f'{w}@o0'])) == r['gt'])
    s = np.zeros(4)
    for k in range(4):
        sc = r['lg'][f'{w}@o{k}']
        for p in range(4): s[(p + k) % 4] += sc[p]
    return int(int(np.argmax(s)) == r['gt'])
cls = sorted({r['video'] for r in Q}); cl = np.array([cls.index(r['video']) for r in Q]); NS = len(cls); W = np.random.default_rng(120).multinomial(NS, [1 / NS] * NS, size=5000)
def est(v, m=None): v = np.asarray(v, float) * (1 if m is None else m); b = W @ np.bincount(cl, weights=v, minlength=NS); lo, hi = np.percentile(b, [2.5, 97.5]); return v.sum(), lo, hi
f3 = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'; RW = ('q', 'a', 'e', 'f', 'f2', 'g', 'h60', 'h30', 'c')
NAME = dict(q='q 只给问题', a='a 窗口里的 30 秒段，不合并', e='e 每个窗口一个 60 秒向量', f='f 两个 30 秒段的键值平均（按 a 的槽位写）', f2='f2 同 f，但两个半段都写在与 e 相同的槽位', g='g 两个 30 秒向量先平均再过投影层', h60='h60 别的视频的 60 秒段', h30='h30 别的视频的 30 秒段', c='c 系统规则合并的证据组（写在最前）')
P(f"# ovo-120 汇总（an120.py 输出；同一个作业 {meta['job']}，{meta['gpu']}，{meta['sec']} 秒，逐题读）"); P('')
P(f"LVBench {len(Q)} 题、{NS} 个视频。证据范围取到 60 秒格子上；窗口数分布 {dict(sorted(collections.Counter(r['n_win'] for r in Q).items()))}；证据超过 8 个窗口而均匀取 8 个的题 {sum(int(r['n_win_all'] > 8) for r in Q)} 道；行 a 用到的 30 秒段数 {min(r['n_seg30'] for r in Q)}–{max(r['n_seg30'] for r in Q)}。"); P('')
RES = {}
for avg in (True, False):
    c = {w: np.array([right(r, w, avg) for r in Q]) for w in RW}; RES[avg] = c
    P(f"## {'4 种选项顺序平均后' if avg else '原选项顺序'}"); P(''); P('| 行 | 答对（共 314） | 减去只给问题 [95% 区间] |'); P('|---|---|---|')
    for w in RW: P(f"| {NAME[w]} | {c[w].sum()} | " + ('–' if w == 'q' else f3(est(c[w] - c['q']))) + ' |')
    P(''); P('| 比较 | 差 [95% 区间] |'); P('|---|---|')
    for nm, x, y in (('e − f（60 秒向量 对 键值平均；主比较）', 'e', 'f'), ('e − f2（槽位与 e 完全相同的键值平均）', 'e', 'f2'), ('e − g（60 秒向量 对 向量平均）', 'e', 'g'), ('a − e（不合并的 30 秒段 对 60 秒向量）', 'a', 'e'), ('a − f（不合并 对 键值平均）', 'a', 'f'), ('a − g', 'a', 'g'),
                      ('e − h60（本视频 对 别的视频，60 秒）', 'e', 'h60'), ('a − h30（本视频 对 别的视频，30 秒）', 'a', 'h30'), ('f − c（按 60 秒格子平均 对 系统规则的组）', 'f', 'c'), ('a − c', 'a', 'c')):
        P(f"| {nm} | {f3(est(c[x] - c[y]))} |")
    P(''); P('| 窗口数 | 题数 | q | a | e | f | f2 | g | h60 | h30 | e − f [95% 区间] | a − e [95% 区间] | e − h60 [95% 区间] |'); P('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for nm, m in (('1 个', np.array([r['n_win'] == 1 for r in Q], float)), ('2–3 个', np.array([2 <= r['n_win'] <= 3 for r in Q], float)), ('4–8 个', np.array([r['n_win'] >= 4 for r in Q], float))):
        P(f"| {nm} | {int(m.sum())} | " + ' | '.join(str(int((c[w] * m).sum())) for w in ('q', 'a', 'e', 'f', 'f2', 'g', 'h60', 'h30')) + f" | {f3(est(c['e'] - c['f'], m))} | {f3(est(c['a'] - c['e'], m))} | {f3(est(c['e'] - c['h60'], m))} |")
    P('')
    if avg:
        tk = lambda r: r['task'] if isinstance(r['task'], str) else ','.join(r['task']); tasks = sorted({tk(r) for r in Q}); P('按题型（答对数：q / a / e / f / g / h60）：'); P(''); P('| ' + ' | '.join(tasks) + ' |'); P('|' + '---|' * len(tasks))
        P('| ' + ' | '.join(str(sum(1 for r in Q if tk(r) == t)) + ' 题' for t in tasks) + ' |'); P('| ' + ' | '.join(' / '.join(str(sum(right(r, w, True) for r in Q if tk(r) == t)) for w in ('q', 'a', 'e', 'f', 'g', 'h60')) for t in tasks) + ' |'); P('')
P('## 不经过 Qwen 的参照：WeMM 余弦（选项分数 = 留下的向量里与该选项文本向量余弦的最大值）'); P('')
P(f"- 用窗口里的 30 秒向量：答对 {sum(int(int(np.argmax(r['cos30'])) == r['gt']) for r in Q)} / {len(Q)}；用 60 秒向量：{sum(int(int(np.argmax(r['cos60'])) == r['gt']) for r in Q)}；用两个 30 秒向量的平均：{sum(int(int(np.argmax(r['cosg'])) == r['gt']) for r in Q)}。"); P('')
ps = json.load(open(f'{R}/proj_stats.json')); o = ps['out']; i_ = ps['inp']
P('## 60 秒向量是否落在投影层见过的输入范围内（20 个视频的全部向量）'); P(''); P('| 输入 | 向量数 | 软 token 的 RMS | 所有段共有的成分占的能量 | 输出离 30 秒输出平均值的相对距离 | 输入（层归一化后）与 30 秒输入平均值的余弦 |'); P('|---|---|---|---|---|---|')
for k, lab in (('30s', '30 秒向量'), ('60s', '60 秒向量'), ('mean_of_two_30s', '两个 30 秒向量的平均')): P(f"| {lab} | {o[k]['n']} | {o[k]['token_rms']} | {o[k]['shared_direction_share']} | {ps['out_rel_dist_from_30s_mean'][k]} | {i_['cos_to_30s_mean'][k]} |")
P(''); P(f"- 投影层输出的平均软 token：60 秒与 30 秒的余弦 {ps['out_mean_cos']['s60_vs_30']}，向量平均与 30 秒的余弦 {ps['out_mean_cos']['g_vs_30']}。一个 60 秒向量与它两个 30 秒半段的平均向量的余弦平均 {i_['cos_60s_vs_mean_of_its_halves']}；两个半段彼此的余弦平均 {i_['cos_between_the_two_halves']}。原始向量的范数（前 3 个视频）：30 秒 {i_['raw_norm']['30s']}，60 秒 {i_['raw_norm']['60s']}。投影层的目标 RMS 是 {ps['vis_rms_scale']:.4f}（输出按它归一，所以 RMS 相同是构造使然）。"); P('')
d = est(RES[True]['e'] - RES[True]['f']); v = '60 秒片段过现有投影层至少不比键值平均差' if d[0] >= -3 else ('投影层要先在更长的片段上训练' if d[0] <= -10 else '部分')
P('## 事先写定的读法（E/frozen_first_tests.jsonl，sha 73d47583c7c4）'); P(''); P(f"- e − f = {f3(d)} → {v}；e − h60 = {f3(est(RES[True]['e'] - RES[True]['h60']))}（本视频的 60 秒段比别的视频的多对多少）。"); P('')
open(f'{R}/an120_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
