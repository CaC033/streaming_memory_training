"""ovo-130 analysis. New rows: results/r130/lvb/<video>.jsonl (m130.py for 5 videos, m130b.py for 15): prefix-state write, both LoRAs, own / other
video, gate 0.2, and the same with the detail store masked. Reference rows are NOT re-run (user rule 2026-11-16): they are read from the
per-question files of earlier jobs and compared across jobs: detail store alone (ovo-123 / 127 / 128 / 129 and this job's own read), stream-state
write with the ovo-126 LoRA (ovo-127 'g0.2:N', ovo-128 'c0.2', ovo-129 'g0.2:O') and with the ovo-129 LoRA (ovo-129 'g0.2:N'), masked diagnostics
(ovo-127 'masked_N', ovo-129 'masked_O' / 'masked_N'). All of them: projector B2, 8K detail store, 512-entry section merged to <= 51 groups, gate 0.2.
Detail-store-wrong lists from results/r123/lvb (152: original option order; 131: four orders summed).
Scoring: original option order (main) and the sum of the letter scores over the 4 cyclic orders. Intervals: bootstrap over the 20 videos, seed 130,
5,000 draws, 2.5 / 97.5 percentiles of the resampled sum of differences. Writes results/r130/an130_out.md."""
import json, os, glob, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r130'; L = []; P = L.append
f3 = lambda t: f'{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]'
def right(lg, gt, w, avg, n=4):
    if not avg: return int(int(np.argmax(lg[f'{w}@o0'])) == gt)
    s = np.zeros(n)
    for k in range(n):
        sc = lg[f'{w}@o{k}']
        for p in range(n): s[(p + k) % n] += sc[p]
    return int(int(np.argmax(s)) == gt)
def rows(pat):
    Q, M = {}, []
    for f in sorted(glob.glob(pat)):
        for r in map(json.loads, open(f)):
            if r.get('kind') == 'q': Q[str(r['id'])] = r
            else: M.append(r)
    return Q, M
class Boot:
    def __init__(s, cl): s.cl = np.asarray(cl); s.n = int(s.cl.max()) + 1; s.DR = np.random.default_rng(130).integers(0, s.n, (5000, s.n))
    def __call__(s, d, m=None):
        d = np.asarray(d, float) * (1 if m is None else m); pv = np.bincount(s.cl, weights=d, minlength=s.n); b = pv[s.DR].sum(1); return d.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5)
Q, VF = rows(f'{R}/lvb/*.jsonl'); VF = [v for v in VF if v.get('kind') == 'video']
ids = sorted(Q, key=int); vids = sorted(set(Q[i]['video'] for i in ids)); cl = [vids.index(Q[i]['video']) for i in ids]; bt = Boot(cl); tk = np.array([Q[i]['task'] for i in ids])
RQ = {n: rows(f'{B}/{p}')[0] for n, p in (('ovo-123', 'results/r123/lvb/*.jsonl'), ('ovo-127', 'results/r127/lvb/*.jsonl'), ('ovo-128', 'results/r128/eval/lvb/*.jsonl'), ('ovo-129', 'results/r129/full/*.jsonl'))}
for n in RQ: assert sorted(RQ[n], key=int) == ids and all(RQ[n][i]['gt'] == Q[i]['gt'] for i in ids), n
DS = RQ['ovo-123']; D152 = np.array([int(int(np.argmax(DS[i]['lg']['r0@o0'])) != DS[i]['gt']) for i in ids]); D131 = np.array([1 - right(DS[i]['lg'], DS[i]['gt'], 'r0', True) for i in ids])
def col(QQ, key, avg, sub=None):
    ii = ids if sub is None else sub
    if f'{key}@o0' not in QQ[ii[0]]['lg'] or (avg and f'{key}@o3' not in QQ[ii[0]]['lg']): return None
    return np.array([right(QQ[i]['lg'], QQ[i]['gt'], key, avg) for i in ii])
LN = {'N': 'ovo-129 的 LoRA（新）', 'O': 'ovo-126 的 LoRA（旧）'}
OS = [('ovo-127', 'g0.2:N', 'masked_N'), ('ovo-128', 'c0.2', None), ('ovo-129', 'g0.2:O', 'masked_O')]; NS = [('ovo-129', 'g0.2:N', 'masked_N')]; EST = {}
P('# ovo-130 分析输出（an130.py）'); P('')
P(f"LVBench {len(ids)} 题 / {len(vids)} 个视频；细节库答错的题：原选项顺序 {int(D152.sum())} 题，四种顺序相加 {int(D131.sum())} 题（名单来自 ovo-123）。")
P(f"本次作业 {'、'.join(sorted(set(v['job'] for v in VF)))}；GPU {'、'.join(sorted(set(v['gpu'].replace('NVIDIA ', '') for v in VF)))}。投影层都是 B2；片段数 {min(v['nT'] for v in VF)}–{max(v['nT'] for v in VF)}，合并成 {max(v['G'] for v in VF)} 组。")
P('本次只新跑“从提示前缀状态写”的行；“从视频流状态写”的行和各参考行取自 ovo-127 / 128 / 129 已有的逐题文件（不同作业、不同次视频流），不重跑。区间按 20 个视频。'); P('')
P('## 1 存下来的键带的位置'); P('')
P('模型的缓存里存的是已经乘过旋转位置编码的键，所以键带的就是写入时用的位置编号；合并时对同组各段的键、值直接取平均。问题的词排在视频流末尾之后（位置 mp+1 起）。'); P('')
P('| 写法 | 写入时看到的内容 | 第 t 段 10 条的位置编号 | 20 个视频里的实际范围 |'); P('|---|---|---|---|')
P(f"| 从提示前缀状态写（本次新跑） | 只有离线提示前缀（{VF[0]['len_pq']} 个词）的键值和 DeltaNet 状态，没有视频 | 该段在视频流里结束处的位置 +1 … +10 | 第一段从 {min(v['TPOS_first_last'][0] for v in VF):,}–{max(v['TPOS_first_last'][0] for v in VF):,} 起，最后一段从 {min(v['TPOS_first_last'][1] for v in VF):,}–{max(v['TPOS_first_last'][1] for v in VF):,} 起 |")
P('| 从视频流状态写（ovo-127 / 128 / 129） | 当时的视频流缓存：前缀 + 细节库 + 最近窗口 + 到那时为止的 DeltaNet 状态 | 同上（与前缀状态写完全相同） | 同上 |')
P(f"| ovo-129 训练时 | 同“从提示前缀状态写” | {VF[0]['QMP']}+1+10t … {VF[0]['QMP']}+10+10t，t ≤ 50（即 {VF[0]['QMP'] + 1} … {VF[0]['QMP'] + 510}）；问题紧跟在最后一个槽位之后 | — |")
P(f"| 问题的词（完整系统） | — | mp+1 起 | mp = {min(v['mp'] for v in VF):,}–{max(v['mp'] for v in VF):,} |"); P('')
P('所以本次的“从提示前缀状态写”只把写入时看到的内容还原成训练时的样子；位置编号仍是视频流里的（问题离最早的片段有几万到十几万个位置），训练时片段和问题都挤在前 600 个位置内。'); P('')
for avg, title in ((False, '原选项顺序（主数）'), (True, '四种选项顺序分数相加')):
    sec = '2' if not avg else '3'; r0 = col(Q, 'r0', avg); mn = col(Q, 'masked_none', avg)
    X = {(w, s): col(Q, f'g0.2:{w}:P:{s}', avg) for w in 'NO' for s in ('own', 'other')}; XM = {(w, s): col(Q, f'masked_{w}:P:{s}', avg) for w in 'NO' for s in ('own', 'other')}
    P(f'## {sec} 完整系统，{title}'); P('')
    R0 = {n: col(RQ[n], 'r0', avg) for n in RQ}; P(f"只用细节库（各作业各流一遍视频，同样的设置）：" + '，'.join(f'{n} {R0[n].sum()}' for n in RQ if R0[n] is not None) + f"，本次 {r0.sum()}；波动范围 {min([r0.sum()] + [R0[n].sum() for n in RQ if R0[n] is not None])}–{max([r0.sum()] + [R0[n].sum() for n in RQ if R0[n] is not None])}。"); P('')
    P(f'### {sec}.1 新跑的行：从提示前缀状态写，片段区单独 softmax × 固定门 0.2'); P('')
    P('| LoRA | 本视频 | 别的视频 | 本 − 只用细节库（本次同一遍视频流） | 别 − 只用细节库 | 本 − 别 | 本对别错 / 本错别对 | 152 题：本 / 别 | 131 题：本 / 别 |'); P('|---|---|---|---|---|---|---|---|---|')
    for w in 'NO':
        a, b = X[(w, 'own')], X[(w, 'other')]; EST[(avg, w)] = bt(a - b)
        P(f"| {LN[w]} | {a.sum()} | {b.sum()} | {f3(bt(a - r0))} | {f3(bt(b - r0))} | {f3(bt(a - b))} | {int(((a == 1) & (b == 0)).sum())} / {int(((a == 0) & (b == 1)).sum())} | {int((a * D152).sum())} / {int((b * D152).sum())} | {int((a * D131).sum())} / {int((b * D131).sum())} |")
    a, b, a2, b2 = X[('N', 'own')], X[('N', 'other')], X[('O', 'own')], X[('O', 'other')]; P(''); P(f"新减旧（都从提示前缀状态写，同一作业）：本视频 {f3(bt(a - a2))}；别的视频 {f3(bt(b - b2))}；（本 − 别）之差 {f3(bt((a - b) - (a2 - b2)))}；152 题上（本 − 别）之差 {f3(bt((a - b) - (a2 - b2), D152))}。"); P('')
    P(f'### {sec}.2 已有的行：从视频流状态写（不重跑），以及与新行的比较'); P('')
    P('| 来源 | LoRA | 本视频 | 别的视频 | 该作业的只用细节库 | 本 − 别 | 152 题：本 / 别 | 同一 LoRA：前缀状态写 减 视频流状态写，（本 − 别）之差 | 新·前缀状态写 减 这一行，（本 − 别）之差 |'); P('|---|---|---|---|---|---|---|---|---|')
    for lab, lst in (('O', OS), ('N', NS)):
        for n, key, _ in lst:
            sa, sb = col(RQ[n], f'{key}:own', avg), col(RQ[n], f'{key}:other', avg)
            if sa is None: continue
            dsame = bt((X[(lab, 'own')] - X[(lab, 'other')]) - (sa - sb)); dnew = bt((X[('N', 'own')] - X[('N', 'other')]) - (sa - sb)); EST[(avg, 'vs', n, lab)] = dnew
            P(f"| {n} | {LN[lab]} | {sa.sum()} | {sb.sum()} | {R0[n].sum()} | {f3(bt(sa - sb))} | {int((sa * D152).sum())} / {int((sb * D152).sum())} | {f3(dsame)} | {f3(dnew)} |")
    P('')
    P(f'### {sec}.3 诊断：遮掉细节库，片段区与其余内容在同一个 softmax 里'); P('')
    MN = {n: col(RQ[n], 'masked_none', avg) for n in RQ}; P('不放片段：' + '，'.join(f'{n} {MN[n].sum()}' for n in RQ if MN[n] is not None) + f'，本次 {mn.sum()}。'); P('')
    P('| 写法 | 来源 | LoRA | 本视频 | 别的视频 | 本 − 不放片段（同一作业） | 本 − 别 | 本对别错 / 本错别对 |'); P('|---|---|---|---|---|---|---|---|')
    for w in 'NO':
        a, b = XM[(w, 'own')], XM[(w, 'other')]; EST[('m', avg, w)] = bt(a - b)
        P(f"| 从提示前缀状态写 | 本次 | {LN[w]} | {a.sum()} | {b.sum()} | {f3(bt(a - mn))} | {f3(bt(a - b))} | {int(((a == 1) & (b == 0)).sum())} / {int(((a == 0) & (b == 1)).sum())} |")
    for lab, lst in (('N', NS), ('O', OS)):
        for n, _, key in lst:
            if key is None: continue
            sa, sb = col(RQ[n], f'{key}:own', avg), col(RQ[n], f'{key}:other', avg)
            if sa is None: continue
            P(f"| 从视频流状态写 | {n} | {LN[lab]} | {sa.sum()} | {sb.sum()} | {f3(bt(sa - MN[n]))} | {f3(bt(sa - sb))} | {int(((sa == 1) & (sb == 0)).sum())} / {int(((sa == 0) & (sb == 1)).sum())} |")
    P('')
    if not avg:
        P(f'### {sec}.4 按题型（原选项顺序，完整系统，从提示前缀状态写，答对题数 本 / 别）'); P(''); P('| 题型 | 题数 | 只用细节库（本次） | 新 LoRA | 旧 LoRA | 旧 LoRA、视频流状态写（ovo-129） |'); P('|---|---|---|---|---|---|')
        sa, sb = col(RQ['ovo-129'], 'g0.2:O:own', avg), col(RQ['ovo-129'], 'g0.2:O:other', avg)
        for t in sorted(set(tk)): k = tk == t; P(f"| {t} | {int(k.sum())} | {int(r0[k].sum())} | {int(X[('N', 'own')][k].sum())} / {int(X[('N', 'other')][k].sum())} | {int(X[('O', 'own')][k].sum())} / {int(X[('O', 'other')][k].sum())} | {int(sa[k].sum())} / {int(sb[k].sum())} |")
        P('')
        v5 = [v['video'] for v in VF if 'S' in (v.get('kinds') or ['P', 'S', 'Q'])]; i5 = [i for i in ids if Q[i]['video'] in v5 and 'g0.2:N:S:own@o0' in Q[i]['lg']]
        if i5:
            P(f'### {sec}.5 同一作业里的并排（只有最先开始的那个作业的 {len(set(Q[i]["video"] for i in i5))} 个视频、{len(i5)} 题；原选项顺序，答对题数 本 / 别）'); P('')
            P('这个作业在改动之前已经开始，按原脚本把三种写法都跑了：从提示前缀状态写（视频流位置）、从视频流状态写、从提示前缀状态写但位置编号用训练时的槽位（15+10t）。题数少，只作旁证。'); P('')
            P(f"只用细节库 {int(col(Q, 'r0', False, i5).sum())}；遮掉细节库、不放片段 {int(col(Q, 'masked_none', False, i5).sum())}。"); P('')
            P('| LoRA | 读法 | 前缀状态写（视频流位置） | 视频流状态写 | 前缀状态写（训练时的槽位位置） |'); P('|---|---|---|---|---|')
            for w in 'NO':
                for pre, nm in (('g0.2:', '完整系统，门 0.2'), ('masked_', '遮掉细节库，同一个 softmax')):
                    P(f"| {LN[w]} | {nm} | " + ' | '.join(f"{int(col(Q, f'{pre}{w}:{wr}:own', False, i5).sum())} / {int(col(Q, f'{pre}{w}:{wr}:other', False, i5).sum())}" for wr in 'PSQ') + ' |')
            P('')
P('## 4 核对与缓存'); P('')
sm = [v['smoke'] for v in VF if v.get('smoke')]
P(f"- 每个作业第一个视频：片段区长度为 0 时读数与只用细节库逐位相同 {'、'.join(s['empty_section_equals_r0'] for s in sm)}；换 LoRA 后模型里的张量与文件的最大差 {max(max(v_ for k_, v_ in s.items() if k_.startswith('lora_swap')) for s in sm)}；前缀状态写的代码放在离线槽位上与 m117 的 write1 逻辑的最大差 {max(max(v_ for k_, v_ in s.items() if k_.startswith('prefix_writer')) for s in sm)}。")
cs = [(v['video'], v['smoke']) for v in VF if v.get('smoke') and any(k_.startswith('cache_reread') for k_ in v['smoke'])]
for vn, s in cs: P(f"- 缓存读回核对（视频 {vn}，全部题 × 4 种顺序，与现场读数逐位相同的次数）：" + '；'.join(f"{ {'r0': '只用细节库', 'masked_none': '遮掉细节库不放片段', 'g0.2:N:P:own': '新 LoRA 前缀状态写 门 0.2 本视频', 'g0.2:N:P:other': '新 LoRA 前缀状态写 门 0.2 别的视频', 'masked_N:P:own': '遮掉细节库 新 LoRA 本视频', 'masked_N:P:other': '遮掉细节库 新 LoRA 别的视频'}.get(k_.split(':', 1)[1], k_)} {v_}" for k_, v_ in s.items() if k_.startswith('cache_reread')) + f"；全部通过：{s.get('cache_pass')}。")
cf = sorted(glob.glob(f'{R}/lvb_cache/*.pt')); P(f"- 缓存 results/r130/lvb_cache：{len(cf)} 个视频，共 {sum(os.path.getsize(f) for f in cf) / 1e9:.2f} GB（每个约 {max([os.path.getsize(f) for f in cf] or [0]) / 1e6:.0f} MB）；没有缓存的视频：{'、'.join(v for v in vids if not os.path.exists(f'{R}/lvb_cache/{v}.pt')) or '无'}。")
T = {k: sum(v['sec'].get(k, 0) for v in VF) for k in ('prefix_writes', 'stream', 'reads_full', 'reads_masked', 'save', 'cache_reread')}
P(f"- 用时（各视频相加）：前缀状态写 {T['prefix_writes']:.0f} 秒，视频流 {T['stream']:.0f} 秒，完整系统读数 {T['reads_full']:.0f} 秒，遮掉细节库的读数 {T['reads_masked']:.0f} 秒，存缓存 {T['save']:.0f} 秒，缓存读回核对 {T['cache_reread']:.0f} 秒，合计 {sum(v['total'] for v in VF):.0f} 秒；显存峰值 {max(v['gb_peak'] for v in VF)} GB。"); P('')
P('## 5 事先写定的读法（sha 0908a5ba7a20）'); P('')
nP = EST[(False, 'N')]; ds = {n: EST[(False, 'vs', n, 'O')] for n, _, _ in OS if (False, 'vs', n, 'O') in EST}
P(f"- 原选项顺序，新 LoRA + 前缀状态写：本 − 别 {f3(nP)}。")
P('- 新·前缀状态写的（本 − 别）减 旧·视频流状态写的（本 − 别）：' + '；'.join(f'对 {n} 的那次 {f3(d)}' for n, d in ds.items()) + '。旧·视频流状态写这一行按规定不重跑，三次已有测量都列出，判定以 ovo-129 那次为准（与本次的 LoRA 是同一对，时间最近）。')
c1 = nP[0] >= 10 and nP[1] > 0; c2 = ds['ovo-129'][0] > 0; call = all(d[0] > 0 for d in ds.values())
P(f"- 门槛：新·前缀状态写 本 − 别 ≥ +10 且区间下端高于 0 → {'满足' if c1 else '不满足'}；新·前缀状态写的（本 − 别）高于旧·视频流状态写的 → 对 ovo-129 {'是' if c2 else '否'}，三次都高于：{'是' if call else '否'}。标签：**{'前缀状态写把增益带进了系统' if c1 and c2 else '部分' if c2 else '否'}**。"); P('')
open(f'{R}/an130_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
