"""ovo-136 analysis -> results/r136/an136_out.md. Main metric = 4-order mean correct (sum over questions of the share of the 4 cyclic option orders
answered right). Clustered bootstrap by video (10,000 draws, seed 0, as an133.py). Existing rows (detail store alone r0, own g0.2:O:P:own, other
g0.2:O:P:other) from results/r130/lvb; new rows (far, shuffle, black, lora_off) from results/r136/lvb; own/r0 re-read in this job only as a check."""
import json, glob, os, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OUT = []
P = lambda *a: OUT.append(' '.join(str(x) for x in a))
def rdd(d):
    Q = {}
    for f in glob.glob(f'{B}/{d}/*.jsonl'):
        for l in open(f):
            x = json.loads(l)
            if x.get('kind') == 'q': Q[x['id']] = x
    return Q
A = rdd('results/r130/lvb'); N = rdd('results/r136/lvb'); ids = sorted(A); assert len(ids) == 314, len(ids); miss = [i for i in ids if i not in N]
P(f'题数 {len(ids)}，ovo-136 缺 {len(miss)} 题'); ids_n = [i for i in ids if i in N]
vids = {i: A[i]['video'] for i in ids}
am = lambda v: int(np.argmax(v))
def ok(x, k, o): v = x['lg'][f'{k}@o{o}']; return int(am(v) == (x['gt'] - o) % len(v))
SRC = {'只用细节库': (A, 'r0'), '本视频片段 own': (A, 'g0.2:O:P:own'), '别的视频片段 other': (A, 'g0.2:O:P:other'), 'far': (N, 'far'), 'shuffle': (N, 'shuffle'), 'black': (N, 'black'), 'lora_off': (N, 'lora_off')}
def vec(nm, Q_ids, orders):
    Q, k = SRC[nm]; return np.array([np.mean([ok(Q[i], k, o) for o in orders]) for i in Q_ids])
def boot(d, vv, n=10000):
    u = sorted(set(vv)); ix = {v: [j for j, w in enumerate(vv) if w == v] for v in u}; S = np.array([d[ix[v]].sum() for v in u]); r = np.random.default_rng(0)
    b = S[r.integers(0, len(u), (n, len(u)))].sum(1); return float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
fm = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
O4 = [0, 1, 2, 3]
far_ids = [i for i in ids_n if 'far@o0' in N[i]['lg']]; skip = [i for i in ids_n if i not in far_ids]
P(f'far 可做 {len(far_ids)} 题；证据组覆盖全部组、不做 far 的 {len(skip)} 题')
# consistency of the re-read rows
P('\n## 本作业重读的 own / 只用细节库 与 ovo-130 是否一致（核对用，不进主表）\n')
for k130, k134, lab in (('g0.2:O:P:own', 'own', 'own'), ('r0', 'r0', '只用细节库')):
    eq = sum(int(N[i]['lg'][f'{k134}@o{o}'] == A[i]['lg'][f'{k130}@o{o}']) for i in ids_n for o in O4); ag = sum(int(am(N[i]['lg'][f'{k134}@o{o}']) == am(A[i]['lg'][f'{k130}@o{o}'])) for i in ids_n for o in O4)
    c1 = sum(np.mean([ok(N[i], k134, o) for o in O4]) for i in ids_n); c0 = sum(np.mean([ok(A[i], k130, o) for o in O4]) for i in ids_n)
    P(f'- {lab}：分数逐位相同 {eq}/{4 * len(ids_n)}，选中选项相同 {ag}/{4 * len(ids_n)}；4 顺序平均 本作业 {c1:.2f}，ovo-130 {c0:.2f}')
P('\n## 主表：LVBench 314 题（写入端 B，完整系统，门 0.2，提示前缀状态写入）\n')
P('| 读法 | 题数 | 原顺序 | 4 种顺序平均 | 对 own 差（4 顺序平均）[95% 区间] | 对只用细节库 差（4 顺序平均）[95% 区间] | 选中第 1 / 2 / 3 / 4 个显示选项（次数） |'); P('|---|---|---|---|---|---|---|')
vv = [vids[i] for i in ids]
own4 = vec('本视频片段 own', ids, O4); r04 = vec('只用细节库', ids, O4); RES = {}
for nm in SRC:
    Q, k = SRC[nm]; I = far_ids if nm == 'far' else ids
    if nm in ('far', 'shuffle', 'black', 'lora_off') and len(I) < (len(far_ids) if nm == 'far' else len(ids)): pass
    x0 = vec(nm, I, [0]); x4 = vec(nm, I, O4); v_ = [vids[i] for i in I]
    o4 = vec('本视频片段 own', I, O4); b4 = vec('只用细节库', I, O4); RES[nm] = (x4.sum(), boot(x4 - o4, v_), boot(x4 - b4, v_), o4.sum(), b4.sum())
    c = collections.Counter(am(Q[i]['lg'][f'{k}@o{o}']) for i in I for o in O4)
    P(f"| {nm} | {len(I)} | {x0.sum():.0f} | {x4.sum():.1f} | {'—' if nm == '本视频片段 own' else fm(boot(x4 - o4, v_))} | {'—' if nm == '只用细节库' else fm(boot(x4 - b4, v_))} | {' / '.join(str(c[j]) for j in range(4))} |")
c = collections.Counter((A[i]['gt'] - o) % 4 for i in ids for o in O4); P(f"| （正确答案所在位置） | 314 | | | | | {' / '.join(str(c[j]) for j in range(4))} |")
P(f'\nfar 那一行与 own 在同一批 {len(far_ids)} 题上比：这批题 own 4 顺序平均 {RES["far"][3]:.1f}，只用细节库 {RES["far"][4]:.1f}，far {RES["far"][0]:.1f}')
# far by number of evidence groups
P('\n## far 按证据组数拆开（4 顺序平均）\n'); P('| 证据组数 | 题数 | 只用细节库 | own | far | far − own [95% 区间] | other（同批题） |'); P('|---|---|---|---|---|---|---|')
for lab, f in (('1 组', lambda n: n == 1), ('2–5 组', lambda n: 2 <= n <= 5), ('6 组以上（不到全部）', lambda n: n >= 6)):
    I = [i for i in far_ids if f(len(A[i]['ev_groups']))]
    if not I: continue
    v_ = [vids[i] for i in I]; o = vec('本视频片段 own', I, O4); fr = vec('far', I, O4)
    P(f"| {lab} | {len(I)} | {vec('只用细节库', I, O4).sum():.1f} | {o.sum():.1f} | {fr.sum():.1f} | {fm(boot(fr - o, v_))} | {vec('别的视频片段 other', I, O4).sum():.1f} |")
# original-order differences too
P('\n## 原顺序下对 own 的差（参考）\n')
for nm in ('far', 'shuffle', 'black', 'lora_off'):
    I = far_ids if nm == 'far' else ids; v_ = [vids[i] for i in I]; P(f"- {nm}：{fm(boot(vec(nm, I, [0]) - vec('本视频片段 own', I, [0]), v_))}")
# pre-stated reading
P('\n## 按写定的读法\n'); own_ = RES['本视频片段 own'][0]; r0_ = RES['只用细节库'][0]
bl = RES['black'][0]; P(f"- black {bl:.1f}，own {own_:.1f}，差 {bl - own_:+.1f}：" + ('在 5 以内 → 系统增益不需要片段内容（条目本身就给）' if abs(bl - own_) <= 5 else '不在 5 以内'))
fr, fo = RES['far'][0], RES['far'][3]; lo = RES['far'][1]
P(f"- far {fr:.1f}，同批 own {fo:.1f}，差 {fr - fo:+.1f}，区间 [{lo[1]:+.1f}, {lo[2]:+.1f}]：" + ('在 3 以内 → 系统没用到证据段' if abs(fr - fo) <= 3 else ('≤ −5 且区间在 0 以下 → 用到了证据段' if (fr - fo <= -5 and lo[2] < 0) else '在两档之间')))
lf = RES['lora_off'][0]; P(f"- lora_off {lf:.1f}（只用细节库 {r0_:.1f}，own {own_:.1f}）：" + ('≤ 只用细节库 + 5 → 无内容增益是 LoRA 训练产生的' if lf <= r0_ + 5 else ('≥ own − 5 → 不是 LoRA 产生的' if lf >= own_ - 5 else '在两档之间')))
P(f"- shuffle {RES['shuffle'][0]:.1f}，对 own {fm(RES['shuffle'][1])}（只描述）")
# ---- added after the first run: same-job comparison and how much each swap changes the answers
P('\n## 同一作业内对比（本作业重读的 own / 只用细节库；排除跨作业数值波动）\n'); P('| 读法 | 题数 | 4 顺序平均 | 对本作业 own 差 [95% 区间] | 原顺序 对本作业 own 差 |'); P('|---|---|---|---|---|')
SRC['own（本作业）'] = (N, 'own'); SRC['只用细节库（本作业）'] = (N, 'r0')
for nm in ('只用细节库（本作业）', 'far', 'shuffle', 'black', 'lora_off'):
    I = far_ids if nm == 'far' else ids; v_ = [vids[i] for i in I]; x4 = vec(nm, I, O4); o4 = vec('own（本作业）', I, O4)
    P(f"| {nm} | {len(I)} | {x4.sum():.1f} | {fm(boot(x4 - o4, v_))} | {fm(boot(vec(nm, I, [0]) - vec('own（本作业）', I, [0]), v_))} |")
P('\n## 每种替换改了多少答案（对本作业 own，题 × 4 顺序）\n'); P('| 读法 | 次数 | 选中选项变了 | 4 个选项分数与 own 的最大差：中位数 / 90% 分位 |'); P('|---|---|---|---|')
for nm, k in (('只用细节库', 'r0'), ('far', 'far'), ('shuffle', 'shuffle'), ('black', 'black'), ('lora_off', 'lora_off')):
    I = far_ids if nm == 'far' else ids; ch = [int(am(N[i]['lg'][f'{k}@o{o}']) != am(N[i]['lg'][f'own@o{o}'])) for i in I for o in O4]
    md = [max(abs(a - b) for a, b in zip(N[i]['lg'][f'{k}@o{o}'], N[i]['lg'][f'own@o{o}'])) for i in I for o in O4]
    P(f'| {nm} | {len(ch)} | {sum(ch)} | {np.median(md):.3f} / {np.percentile(md, 90):.3f} |')
ch = [int(am(A[i]['lg'][f'g0.2:O:P:other@o{o}']) != am(A[i]['lg'][f'g0.2:O:P:own@o{o}'])) for i in ids for o in O4]; P(f'| （ovo-130 other 对 ovo-130 own） | {len(ch)} | {sum(ch)} | |')
GP = {}
for f in glob.glob(f'{B}/results/r136/lvb/*.jsonl'):
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'video': GP[x['video']] = (x['gpu'], x['job'], x['mode'])
P('\n## 各视频的 GPU / 作业\n'); P('; '.join(f'{v} {g[0].replace("NVIDIA ", "")} {g[1]} {g[2]}' for v, g in sorted(GP.items())))
open(f'{B}/results/r136/an136_out.md', 'w').write('# ovo-136 分析输出（an136.py）\n' + '\n'.join(OUT) + '\n'); print('\n'.join(OUT))
