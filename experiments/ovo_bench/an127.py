"""ovo-127 summary (the report copies these tables). Inputs: results/r127/lvb/<video>.jsonl (m127.py); results/r123/lvb/*.jsonl for the
detail-store-wrong question lists (main: r0 wrong in the original option order; second: r0 wrong after summing the four option orders' scores)
and for the reproduction check of write side O. Scoring: original option order (main) and the four orders' scores summed, from the same reads.
Intervals: bootstrap over the 20 videos, seed 127, 5,000 draws, 2.5 / 97.5 percentiles of the resampled sum of differences."""
import json, os, glob, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r127'; L = []; P = L.append
Q = {}; VR = []
for f in sorted(glob.glob(f'{R}/lvb/*.jsonl')):
    for r in map(json.loads, open(f)):
        if r['kind'] == 'q': Q[str(r['id'])] = r
        else: VR.append(r)
DS = {}
for f in sorted(glob.glob(f'{B}/results/r123/lvb/*.jsonl')):
    for r in map(json.loads, open(f)):
        if r['kind'] == 'q': DS[str(r['id'])] = r
ids = sorted(Q, key=int); vids = sorted(set(Q[i]['video'] for i in ids)); vi = np.array([vids.index(Q[i]['video']) for i in ids]); n = len(ids)
def right(lg, gt, w, avg):
    if not avg: return int(int(np.argmax(lg[f'{w}@o0'])) == gt)
    s = np.zeros(4)
    for k in range(4):
        sc = lg[f'{w}@o{k}']
        for p in range(4): s[(p + k) % 4] += sc[p]
    return int(int(np.argmax(s)) == gt)
rng = np.random.default_rng(127); DR = rng.integers(0, len(vids), (5000, len(vids)))
def ci(d, m=None):
    d = np.asarray(d, float) * (1 if m is None else m); pv = np.array([d[vi == j].sum() for j in range(len(vids))]); s = pv[DR].sum(1); return d.sum(), np.percentile(s, 2.5), np.percentile(s, 97.5)
f3 = lambda t: f'{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]'
WN = dict(N='N：B2 投影层 + ovo-126 的 LoRA', O='O：ovo-104 投影层 + ovo-121 的 LoRA'); MN = {'': '同一个 softmax', 'g0.2:': '单独 softmax × 0.2'}
NAMES = ['r0', 'masked_none'] + [f'{m}{w}:{s}' for m in ('', 'g0.2:', 'masked_') for w in 'NO' for s in ('own', 'other')]
D152 = np.array([int(int(np.argmax(DS[i]['lg']['r0@o0'])) != DS[i]['gt']) for i in ids]); D131 = np.array([1 - right(DS[i]['lg'], DS[i]['gt'], 'r0', True) for i in ids])
P('# ovo-127 汇总（an127.py 输出）'); P('')
P(f"LVBench {n} 题、{len(vids)} 个视频；作业 {'、'.join(sorted(set(v['job'] for v in VR)))}；GPU {'、'.join(sorted(set(v['gpu'].replace('NVIDIA ', '') for v in VR)))}；片段区合并后的组数 {min(v['G'] for v in VR)}–{max(v['G'] for v in VR)}（每组 10 条）；细节库超出预算 {max(v['budget']['carved'] for v in VR)} 条。"); P('')
P('写入端 N = ovo-125 的 B2 投影层 + ovo-126 的 LoRA（最后一步）；写入端 O = ovo-104 的投影层 + ovo-121 接着训的 LoRA（ovo-123 用的那套）。两套在同一次视频流里写出。'); P('')
P('“只用细节库”= 不放片段区；“本视频”= 片段区里是本视频各 30 秒段写出的条目；“别的视频”= 换成另一个视频的段写出的条目（位置相同）。区间按 20 个视频自助抽样。'); P('')
RT = {}; EST = {}
for avg, title in ((False, '原选项顺序（主数）'), (True, '四种选项顺序分数相加')):
    X = {w: np.array([right(Q[i]['lg'], Q[i]['gt'], w, avg) for i in ids]) for w in NAMES}; RT[avg] = X; r0 = X['r0']
    P(f'## {"1" if not avg else "2"} {title}'); P('')
    P(f"只用细节库：{r0.sum()} / {n}。遮掉细节库、不放片段：{X['masked_none'].sum()} / {n}。"); P('')
    P('### 完整系统（细节库 + 片段区）'); P('')
    P('| 写入端 | 读法 | 本视频 | 别的视频 | 本视频 − 只用细节库 | 别的视频 − 只用细节库 | 本视频 − 别的视频 |'); P('|---|---|---|---|---|---|---|')
    for w in 'NO':
        for m in MN:
            a, b = X[f'{m}{w}:own'], X[f'{m}{w}:other']; EST[(avg, w, m)] = (ci(a - r0), ci(a - b))
            P(f'| {WN[w]} | {MN[m]} | {a.sum()} | {b.sum()} | {f3(ci(a - r0))} | {f3(ci(b - r0))} | {f3(ci(a - b))} |')
    P('')
    P('### N 减 O'); P('')
    P('| 读法 | 本视频：N − O | 别的视频：N − O | （本 − 别）：N − O |'); P('|---|---|---|---|')
    for m in MN:
        a, b, a2, b2 = X[f'{m}N:own'], X[f'{m}N:other'], X[f'{m}O:own'], X[f'{m}O:other']
        P(f'| {MN[m]} | {f3(ci(a - a2))} | {f3(ci(b - b2))} | {f3(ci((a - b) - (a2 - b2)))} |')
    P('')
    P('### 答对的题怎么变（相对只用细节库）'); P('')
    P('| 写入端 | 读法 | 片段 | 细节库错→对 | 细节库对→错 | 净 |'); P('|---|---|---|---|---|---|')
    for w in 'NO':
        for m in MN:
            for s, sn in (('own', '本视频'), ('other', '别的视频')):
                a = X[f'{m}{w}:{s}']; g = int(((r0 == 0) & (a == 1)).sum()); l = int(((r0 == 1) & (a == 0)).sum()); P(f'| {w} | {MN[m]} | {sn} | {g} | {l} | {g - l:+d} |')
    P('')
    P('### 本视频与别的视频答得不一样的题'); P('')
    P('| 写入端 | 读法 | 本视频对、别的视频错 | 本视频错、别的视频对 | 差 |'); P('|---|---|---|---|---|')
    for w in 'NO':
        for m, mname in list(MN.items()) + [('masked_', '遮掉细节库')]:
            a, b = X[f'{m}{w}:own'], X[f'{m}{w}:other']; g = int(((a == 1) & (b == 0)).sum()); l = int(((a == 0) & (b == 1)).sum()); P(f'| {w} | {mname} | {g} | {l} | {g - l:+d} |')
    P('')
    P('### 诊断：遮掉细节库，只留片段区'); P('')
    P('| 写入端 | 不放片段 | 本视频 | 别的视频 | 本视频 − 不放片段 | 本视频 − 别的视频 |'); P('|---|---|---|---|---|---|'); mn = X['masked_none']
    for w in 'NO':
        a, b = X[f'masked_{w}:own'], X[f'masked_{w}:other']; P(f'| {WN[w]} | {mn.sum()} | {a.sum()} | {b.sum()} | {f3(ci(a - mn))} | {f3(ci(a - b))} |')
    a, b, a2, b2 = X['masked_N:own'], X['masked_N:other'], X['masked_O:own'], X['masked_O:other']; P(''); P(f'遮掉细节库时 N − O：本视频 {f3(ci(a - a2))}；（本 − 别）{f3(ci((a - b) - (a2 - b2)))}。'); P('')
    P('### 细节库答错的题'); P('')
    P(f'主定义：ovo-123 里只用细节库、原选项顺序答错的 {D152.sum()} 题；第二列：ovo-123 里四种顺序相加后答错的 {D131.sum()} 题。本作业只用细节库在 152 题上答对 {int((r0 * D152).sum())}、在 131 题上答对 {int((r0 * D131).sum())}。这两组题是按“只用细节库答错”挑出来的：与本节计分相同的那一组（原顺序对应 152 题，四种顺序相加对应 131 题）在本作业里只用细节库几乎全错，另一组因为计分不同本来就有一部分是对的。挑出来的错题只要读法有任何改动就会翻对一批，所以片段内容的作用要看“本视频对别的视频”，不看“比只用细节库多对多少”。'); P('')
    P('| 写入端 | 读法 | 152 题：本视频 / 别的视频 答对 | 152 题：本 − 别 | 152 题：本 − 只用细节库（本作业） | 131 题：本视频 / 别的视频 答对 | 131 题：本 − 别 |'); P('|---|---|---|---|---|---|---|')
    for w in 'NO':
        for m, mname in list(MN.items()) + [('masked_', '遮掉细节库')]:
            a, b = X[f'{m}{w}:own'], X[f'{m}{w}:other']; base = mn if m == 'masked_' else r0
            P(f"| {w} | {mname} | {int((a * D152).sum())} / {int((b * D152).sum())} | {f3(ci(a - b, D152))} | {f3(ci(a - base, D152))}{'（相对遮掉细节库、不放片段）' if m == 'masked_' else ''} | {int((a * D131).sum())} / {int((b * D131).sum())} | {f3(ci(a - b, D131))} |")
    P('')
    tasks = sorted(set(Q[i]['task'] for i in ids)); tk = np.array([Q[i]['task'] for i in ids])
    P('### 按题型（答对题数）'); P('')
    P('| 题型 | 题数 | 只用细节库 | N 同一个 softmax：本 / 别 | N 单独 softmax × 0.2：本 / 别 | O 同一个 softmax：本 / 别 | O 单独 softmax × 0.2：本 / 别 | 遮掉细节库：不放 / N 本 / N 别 / O 本 / O 别 |'); P('|---|---|---|---|---|---|---|---|')
    for t in tasks:
        k = tk == t; c = lambda w: int(X[w][k].sum())
        P(f"| {t} | {int(k.sum())} | {c('r0')} | {c('N:own')} / {c('N:other')} | {c('g0.2:N:own')} / {c('g0.2:N:other')} | {c('O:own')} / {c('O:other')} | {c('g0.2:O:own')} / {c('g0.2:O:other')} | {c('masked_none')} / {c('masked_N:own')} / {c('masked_N:other')} / {c('masked_O:own')} / {c('masked_O:other')} |")
    P('')
# ---------------- checks
P('## 3 核对'); P('')
sm = [v['smoke'] for v in VR if v.get('smoke')]
P(f"- 每个作业第一个视频的检查（{len(sm)} 个作业）：片段区长度为 0 时读数与只用细节库逐位相同 {'、'.join(s['empty_section_equals_r0'] for s in sm)}；换 LoRA 后模型里的张量与文件的最大差 N {max(s['lora_swap_maxdiff_N'] for s in sm)}、O {max(s['lora_swap_maxdiff_O'] for s in sm)}；全部通过 = {all(s['pass'] for s in sm)}。")
ws = VR[0]['write_sides']; P(f"- 权重文件：N 投影层 {ws['N']['proj']}、LoRA {ws['N']['lora']}（训练步数 {ws['N']['step']}，{ws['N']['tensors']} 个张量）；O 投影层 {ws['O']['proj']}、LoRA {ws['O']['lora']}（训练步数 {ws['O']['step']}）。门 = {VR[0]['gate']}。")
P('- 与 ovo-123 对照（同样的权重和设置，不同作业）：'); P(''); P('| 读法 | ovo-123 答对（原顺序） | 本作业答对（原顺序） | 两次都对 | 选的选项相同的题数 | 分数最大差 |'); P('|---|---|---|---|---|---|')
for a, b, nm in (('r0', 'r0', '只用细节库'), ('W2:own', 'O:own', 'O 本视频，同一个 softmax'), ('W2:other', 'O:other', 'O 别的视频，同一个 softmax'), ('masked_none', 'masked_none', '遮掉细节库、不放片段'), ('masked_W2:own', 'masked_O:own', '遮掉细节库 + O 本视频'), ('masked_W2:other', 'masked_O:other', '遮掉细节库 + O 别的视频')):
    x = np.array([right(DS[i]['lg'], DS[i]['gt'], a, False) for i in ids]); y = RT[False][b]; same = sum(int(np.argmax(DS[i]['lg'][a + '@o0'])) == int(np.argmax(Q[i]['lg'][b + '@o0'])) for i in ids); md = max(float(np.abs(np.array(DS[i]['lg'][a + '@o0']) - np.array(Q[i]['lg'][b + '@o0'])).max()) for i in ids)
    P(f'| {nm} | {x.sum()} | {y.sum()} | {int((x * y).sum())} | {same} / {n} | {md:.3f} |')
P('')
T = {k: sum(v['sec'].get(k, 0) for v in VR) for k in ('stream', 'reads_full', 'reads_masked')}; P(f"- 用时（各视频相加）：视频流 {T['stream']:.0f} 秒（含写片段），完整系统读数 {T['reads_full']:.0f} 秒，遮掉细节库的读数 {T['reads_masked']:.0f} 秒，合计 {sum(v['total'] for v in VR):.0f} 秒；显存峰值 {max(v['gb_peak'] for v in VR)} GB。"); P('')
# ---------------- frozen reading
P('## 4 事先写定的读法（sha 996a8c80e46a）'); P('')
P('| N 的读法 | 本视频 − 只用细节库（原顺序） | 本视频 − 别的视频（原顺序） | 条件一（≥ +5） | 条件二（≥ +5 且区间下端 > 0） |'); P('|---|---|---|---|---|'); full = part = False
for m in MN:
    e0, e1 = EST[(False, 'N', m)]; c1 = e0[0] >= 5; c2 = e1[0] >= 5 and e1[1] > 0; full |= c1 and c2; part |= e1[0] > 0
    P(f"| {MN[m]} | {f3(e0)} | {f3(e1)} | {'满足' if c1 else '不满足'} | {'满足' if c2 else '不满足'} |")
P(''); P('标签：**' + ('片段带来了内容' if full else '部分（本 − 别 > 0，但没达到写定的两个条件）' if part else '否') + '**。'); P('')
open(f'{R}/an127_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
