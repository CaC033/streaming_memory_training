"""ovo-124 summary (the report copies these tables). Inputs: results/r124/items.json (m124prep.py), score_<W>.jsonl (m124.py; W = P1, L, PC),
wemm_text.npz + wemm_text_sents.json (m124w.py), WeMM segment vectors results/r104/tiles. Win = the own sentence's score is strictly higher.
Score A = mean per-token log-likelihood of the sentence read from the segment's 10 entries; score B = A minus the same sentence's mean log-likelihood
with no segment entries. 95% intervals: bootstrap over the 30 source videos (seed 124, 5,000 draws; ratio of resampled wins to resampled items)."""
import json, os, glob, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r124'; L = []; P = L.append
D = json.load(open(f'{R}/items.json')); IT = D['items']; ST = D['stats']; KS = ('own', 'n1', 'n2', 'n3'); n = len(IT)
NK = dict(n1='N1 别的源视频', n2='N2 同一源视频的另一时刻', n3='N3 WeMM 向量最相近的别的视频片段')
vids = sorted({it['video'] for it in IT}); cl = np.array([vids.index(it['video']) for it in IT]); NS = len(vids); Wt = np.random.default_rng(124).multinomial(NS, [1 / NS] * NS, size=5000)
def rate(w, m=None):
    w = np.asarray(w, float); m = np.ones(len(w)) if m is None else np.asarray(m, float); a = np.bincount(cl, weights=w * m, minlength=NS); b = np.bincount(cl, weights=m, minlength=NS)
    return (a.sum() / max(b.sum(), 1e-9), *np.percentile((Wt @ a) / np.maximum(Wt @ b, 1e-9), [2.5, 97.5]))
fr = lambda t: f'{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]'
SC = {}; META = {}; WN = dict(P1='现有投影层，不带 LoRA', L='现有投影层 + ovo-118 的 LoRA', PC='ovo-122 投影层 + LoRA 一起训（100% 题）')
for W in ('P1', 'L', 'PC'):
    f = f'{R}/score_{W}.jsonl'
    if not os.path.exists(f): continue
    rows = list(map(json.loads, open(f))); q = {r['id']: r for r in rows if r['kind'] == 'q'}; META[W] = next(r for r in rows if r['kind'] == 'meta')
    A = np.array([[q[it['id']][f'own_seg:{k}'] for k in KS] for it in IT]); N = np.array([[q[it['id']][f'none:{k}'] for k in KS] for it in IT]); T = np.array([[q[it['id']]['own_seg:own']] + [q[it['id']][f'{k}_seg:own'] for k in KS[1:]] for it in IT])
    SC[f'{W}_B'] = dict(sent=A - N, trans=T, name=f'Qwen 分数 B，{WN[W]}'); SC[f'{W}_A'] = dict(sent=A, trans=T, name=f'Qwen 分数 A，{WN[W]}'); META[W]['none_again_maxdiff'] = float(max(abs(q[it['id']]['none_again:own'] - q[it['id']]['none:own']) for it in IT)); META[W]['A'] = A; META[W]['N'] = N
if os.path.exists(f'{R}/wemm_text.npz'):
    Et = np.load(f'{R}/wemm_text.npz')['E']; Et = Et / np.linalg.norm(Et, axis=1, keepdims=True); ix = {s: i for i, s in enumerate(json.load(open(f'{R}/wemm_text_sents.json')))}; TW = {}
    def vec(stream, t):
        if stream not in TW: w = np.load(f'{B}/results/r104/tiles/{stream}.npz')['tile'].astype(np.float32); TW[stream] = w / np.linalg.norm(w, axis=1, keepdims=True)
        return TW[stream][t]
    Cs = np.array([[float(Et[ix[it[k]['sent']]] @ vec(it['stream'], it['t'])) for k in KS] for it in IT]); Ct = np.array([[float(Et[ix[it['own']['sent']]] @ (vec(it['stream'], it['t']) if k == 'own' else vec(it[k]['stream'], it[k]['t']))) for k in KS] for it in IT])
    SC['WeMM'] = dict(sent=Cs, trans=Ct, name='WeMM 余弦（不经过 Qwen）')
ORDER = [k for k in ('P1_B', 'P1_A', 'WeMM', 'L_B', 'L_A', 'PC_B', 'PC_A') if k in SC]
P('# ovo-124 汇总（an124.py 输出）'); P('')
P('## 1 题目'); P('')
P(f"- 验证流 {ST['val_streams']} 条、源视频 {ST['val_videos']} 个、30 秒片段 {ST['segments']} 个；有合格“本片段句子”且三种不对的句子都能取到的片段 {ST['eligible']} 个（{ST['no_own_sentence']} 个片段没有合格句子）；随机取 {ST['items']} 个（种子 124），来自 {ST['item_videos']} 个源视频，每个视频 {ST['items_per_video_min_max'][0]}–{ST['items_per_video_min_max'][1]} 个。")
P(f"- 本片段句子平均 {ST['own_ntok_mean']} 个 token；来自重叠最多的场景的 {ST['own_from_largest_overlap_scene']} 个；恰好是描述第一句的 {ST['own_first_sentence_of_description']} 个。不同的句子共 {ST['distinct_sentences']} 句。"); P('')
P('| 不对的句子 | 平均 token 数 | 长度在 ±30% 内的题数 | 它所在片段与本片段的 WeMM 余弦（平均） | 备注 |'); P('|---|---|---|---|---|')
for k in KS[1:]: P(f"| {NK[k]} | {ST[f'{k}_ntok_mean']} | {ST[f'{k}_len_ok']} / {n} | {ST[f'{k}_seg_cos_mean']} | " + (f"相隔片段数中位数 {ST['n2_dist_median']:.0f}" if k == 'n2' else (f"用的是余弦最高的那个片段的 {ST['n3_cos_rank0']} 题" if k == 'n3' else '随机')) + ' |')
P('')
P('## 2 主表：给本片段的记录，本片段那句是否比不对的句子更容易（胜出比例 [95% 区间]；两选一随机 0.5，四选一随机 0.25）'); P('')
P('| 打分 | 对 N1 别的源视频 | 对 N2 同一源视频另一时刻 | 对 N3 最相近的别的视频片段 | 四选一正确率 | 平均差：本句 − N2 句 |'); P('|---|---|---|---|---|---|')
for k in ORDER:
    s = SC[k]['sent']; P(f"| {SC[k]['name']} | " + ' | '.join(fr(rate(s[:, 0] > s[:, j])) for j in (1, 2, 3)) + f" | {fr(rate(s.argmax(1) == 0))} | {float((s[:, 0] - s[:, 2]).mean()):+.4f} |")
P(''); P('（分数 A、B 的单位是每个 token 的对数似然；WeMM 一行是余弦。四选一 = 本句在四句里分数最高。）'); P('')
P('各句的平均分数（给本片段的记录读 / 不给任何片段记录读 / 两者之差 = 分数 B）：'); P(''); P('| 权重 | 本片段句子 | N1 句 | N2 句 | N3 句 |'); P('|---|---|---|---|---|')
for W in META: A, N = META[W]['A'], META[W]['N']; P(f'| {WN[W]} | ' + ' | '.join(f'{A[:, j].mean():.3f} / {N[:, j].mean():.3f} / {(A[:, j] - N[:, j]).mean():+.3f}' for j in range(4)) + ' |')
P('')
P('## 3 转置比较：同一句（本片段那句），用本片段的记录读是否比用别的片段的记录读更容易（同第一阶段的检查；胜出比例 [95% 区间]）'); P('')
P('| 打分 | 对 N1 的片段（别的源视频） | 对 N2 的片段（同一源视频另一时刻） | 对 N3 的片段（最相近的别的视频片段） | 四个片段里本片段最高 |'); P('|---|---|---|---|---|')
for k in [k for k in ORDER if not k.endswith('_B')]:
    s = SC[k]['trans']; nm = SC[k]['name'].replace('分数 A，', ''); P(f"| {nm} | " + ' | '.join(fr(rate(s[:, 0] > s[:, j])) for j in (1, 2, 3)) + f" | {fr(rate(s.argmax(1) == 0))} |")
P(''); P('（转置比较里句子相同，“不给片段记录”的分数相同，所以分数 A 和 B 的胜负完全一样。第一阶段当时的检查：整段描述、别的视频的片段，400 组里 398 组本片段更容易。）'); P('')
P('## 4 按“本片段与不对句子所在片段的 WeMM 余弦”三等分'); P('')
for j, k in ((2, 'n2'), (3, 'n3'), (1, 'n1')):
    cs = np.array([it[k]['seg_cos'] for it in IT]); e1, e2 = np.percentile(cs, [100 / 3, 200 / 3]); bins = [cs <= e1, (cs > e1) & (cs <= e2), cs > e2]
    P(f'### {NK[k]}'); P(''); P('| 打分 | ' + ' | '.join(f'余弦 {cs[b].min():.2f}–{cs[b].max():.2f}（{int(b.sum())} 题）' for b in bins) + ' |'); P('|---|---|---|---|')
    for q in [q for q in ('P1_B', 'P1_A', 'WeMM', 'L_B', 'PC_B') if q in SC]: s = SC[q]['sent']; P(f"| {SC[q]['name']}：句子比较 | " + ' | '.join(fr(rate(s[:, 0] > s[:, j], b)) for b in bins) + ' |')
    for q in [q for q in ('P1_A', 'WeMM') if q in SC]: s = SC[q]['trans']; P(f"| {SC[q]['name'].replace('分数 A，', '')}：转置比较 | " + ' | '.join(fr(rate(s[:, 0] > s[:, j], b)) for b in bins) + ' |')
    P('')
if 'P1_B' in SC and 'WeMM' in SC:
    P('## 5 逐题对照：WeMM 余弦 × Qwen 分数 B（现有投影层）'); P(''); P('| 不对的句子 | 两边都选对 | 只有 WeMM 对 | 只有 Qwen 对 | 都错 |'); P('|---|---|---|---|---|'); q, w = SC['P1_B']['sent'], SC['WeMM']['sent']
    for j, k in ((1, 'n1'), (2, 'n2'), (3, 'n3')): a = q[:, 0] > q[:, j]; b = w[:, 0] > w[:, j]; P(f'| {NK[k]} | {int((a & b).sum())} | {int((~a & b).sum())} | {int((a & ~b).sum())} | {int((~a & ~b).sum())} |')
    P(''); a = q[:, 0] > q[:, 2]; b = w[:, 0] > w[:, 2]; ex = [i for i in range(n) if b[i] and not a[i]][:15]
    P(f'## 6 例子：WeMM 选对而 Qwen（分数 B，现有投影层）选错的 N2 题（共 {int((~a & b).sum())} 题，按题号取前 15 个；题目本身是随机抽的）'); P('')
    for i in ex:
        it = IT[i]; A, N = META['P1']['A'], META['P1']['N']
        P(f"- 题 {it['id']}（视频 {it['video']}，本片段从 {it['a']} 秒起；N2 片段从 {it['n2']['a']} 秒起，相隔 {it['n2']['dist_segments']} 个片段，两片段的 WeMM 余弦 {it['n2']['seg_cos']:.2f}）")
        P(f"  - 本片段句子：{it['own']['sent']}（分数 B {q[i, 0]:+.3f}，A {A[i, 0]:.3f}，不给片段 {N[i, 0]:.3f}；WeMM 余弦 {w[i, 0]:.3f}）")
        P(f"  - N2 句子：{it['n2']['sent']}（分数 B {q[i, 2]:+.3f}，A {A[i, 2]:.3f}，不给片段 {N[i, 2]:.3f}；WeMM 余弦 {w[i, 2]:.3f}）")
    P('')
P('## 7 核对'); P('')
for W in META: m = META[W]; P(f"- {WN[W]}（作业 {m['job']}，{m['gpu']}，{m['sec']} 秒，{m['n']} 题）：不给片段记录的分数在读过别的片段之后重算，最大差 {m['none_again_maxdiff']:.6f}。")
if 'P1_A' in SC: s = SC['P1_A']['trans']; s2 = SC['P1_B']['sent']; P(f"- 别的视频那一组的方向（现有投影层）：转置比较里本片段胜出 {int((s[:, 0] > s[:, 1]).sum())} / {n}；句子比较（分数 B）本句胜出 {int((s2[:, 0] > s2[:, 1]).sum())} / {n}。第一阶段的检查是 398 / 400。")
for f in sorted(glob.glob(f'{R}/logs/m124w_*.out')):
    for l in open(f):
        if l.startswith('WEMM_TEXT'): d = json.loads(l[len('WEMM_TEXT'):]); P(f"- WeMM 文字一侧（作业 {d['job']}，{d['gpu']}）：{d['n']} 句、{d['dim']} 维、{d['sec']} 秒；同一句单独编码与成批编码的余弦 {d['single_vs_batched_cos']:.5f}；模板示例：{d['example']}")
P('')
P('## 8 事先写定的读法（E/frozen_first_tests.jsonl，sha 55874b2ee24b）'); P('')
if 'P1_B' in SC and 'WeMM' in SC:
    q, w = SC['P1_B']['sent'], SC['WeMM']['sent']; rq = rate(q[:, 0] > q[:, 2]); rw = rate(w[:, 0] > w[:, 2])
    v = ('现有对齐已经能分开相近的描述，再加难反例的描述目标是多余的' if rq[0] >= 0.85 else ('翻译这一步丢了相近内容之间的区别，用相近句子训练是有依据的' if (rq[0] <= 0.70 and rw[0] >= 0.85) else ('向量里就没有' if rw[0] <= 0.70 else '部分')))
    P(f'- 主指标（现有投影层、分数 B、N2 同一源视频另一时刻）：Qwen 胜出比例 {fr(rq)}；同一批题上 WeMM 余弦 {fr(rw)} → {v}')
P('')
open(f'{R}/an124_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
