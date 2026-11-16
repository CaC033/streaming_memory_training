"""ovo-128 summary (the report copies these tables). Inputs: results/r128/logs/m128p_*.out + m128s_*.out (STREAM lines of the precompute),
results/r128/train/{log,val}.jsonl + selected.json, results/r128/eval/lvb/*.jsonl, results/r128/eval/val_{matched,k8}/*.jsonl (m128e.py);
results/r123/lvb/*.jsonl for the detail-store-wrong question lists (152: r0 wrong in the original option order; 131: wrong after summing the
four orders) and results/r127/lvb/*.jsonl for the in-job reference check of the constant-gate read. Scoring: original option order (main) and
the cyclic option orders' scores summed. Intervals: bootstrap over clusters (LVBench: 20 videos; validation: source videos of the questions),
seed 128, 5,000 draws, 2.5 / 97.5 percentiles of the resampled sum of differences."""
import json, os, glob, numpy as np, collections
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r128'; L = []; P = L.append
f3 = lambda t: f'{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]'; mr = lambda v, f='%.3f': (f + '（' + f + '–' + f + '）') % (np.median(v), np.min(v), np.max(v))
def right(lg, gt, w, avg, n=4):
    if not avg: return int(int(np.argmax(lg[f'{w}@o0'])) == gt)
    s = np.zeros(n)
    for k in range(n):
        sc = lg[f'{w}@o{k}']
        for p in range(n): s[(p + k) % n] += sc[p]
    return int(int(np.argmax(s)) == gt)
def loadq(pat, kind='video'):
    Q, VR = {}, []
    for f in sorted(glob.glob(pat)):
        for r in map(json.loads, open(f)):
            if r['kind'] == 'q': Q.setdefault(str(r['id']), []).append(r)
            else: VR.append(r)
    return Q, VR
class Boot:
    def __init__(s, cl): s.cl = np.asarray(cl); s.n = int(s.cl.max()) + 1; s.DR = np.random.default_rng(128).integers(0, s.n, (5000, s.n))
    def __call__(s, d, m=None):
        d = np.asarray(d, float) * (1 if m is None else m); pv = np.bincount(s.cl, weights=d, minlength=s.n); b = pv[s.DR].sum(1); return d.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5)
P('# ovo-128 汇总（an128.py 输出）'); P('')
# ---------------- 1 precompute
ST = {}
for f in sorted(glob.glob(f'{R}/logs/m128s_*.out') + glob.glob(f'{R}/logs/m128p_*.out')):
    out = None
    for l in open(f, errors='ignore'):
        if l.startswith('WRITE SIDE'): out = l.split(' out ')[1].split()[0].split('/pre/')[1]; gpu_ = l.split(' gpu ')[1].strip().replace('NVIDIA ', '')
        elif l.startswith('STREAM '):
            r = json.loads(l[7:]); r['file'] = os.path.basename(f); r['gpu'] = gpu_
            if r['tokens'] < 1000: r['tokens'] = int(round((r['old'] + r['rec']) / r['kept_share']))
            ST[(out, r['target'])] = r
P('## 1 预先计算与细节库预算'); P('')
P('保留比例 = 有细节库的层里（细节库 + 最近窗口）的条目数 ÷ 整条流的画面 token 数。“匹配预算”= 在 2K / 4K / 8K 里取预计保留比例最接近 LVBench 中位数 0.228 的一档。'); P('')
P('| 数据 | 条数 | 时长（秒） | 整条流 token 数 | 8K 下的保留比例（预计） | 用的预算（条数） | 实际保留比例 | 每条流用时（秒） |'); P('|---|---|---|---|---|---|---|---|')
for out, nm in (('train', '训练流（前 50 对）'), ('val', '验证流（匹配预算）'), ('val8k', '验证流（8K）')):
    rs = [r for (o, t), r in ST.items() if o == out]
    if rs: P(f"| {nm} | {len(rs)} | {mr([r['nC'] for r in rs], '%.0f')} | {mr([r['tokens'] for r in rs], '%.0f')} | {mr([r['pred']['8192'] for r in rs])} | {'、'.join(f'{b}: {c}' for b, c in sorted(collections.Counter(r['bud'] for r in rs).items()))} | {mr([r['kept_share'] for r in rs])} | {mr([r['total'] for r in rs], '%.0f')} |")
QL, VL = loadq(f'{R}/eval/lvb/*.jsonl')
if VL: P(f"| LVBench（评测，8K） | {len(VL)} | {mr([v['nC'] for v in VL], '%.0f')} | {mr([v['tokens'] for v in VL], '%.0f')} | – | 8192: {len(VL)} | {mr([v['kept_share'] for v in VL])} | {mr([v['total'] for v in VL], '%.0f')} |")
P('')
tr = [r for (o, t), r in ST.items() if o == 'train']
if tr: P(f"训练流共 {sum(r['q'] for r in tr)} 次提问；存盘时固定门 0.2 的读数（原选项顺序）：不读 {sum(r['right']['none'] for r in tr)}、本视频 {sum(r['right']['c02_own'] for r in tr)}、别的视频 {sum(r['right']['c02_other'] for r in tr)} 次答对。预先计算用的 GPU（全部 {len(ST)} 次视频流）：{'、'.join(f'{g} {c} 次' for g, c in sorted(collections.Counter(r['gpu'] for r in ST.values()).items()))}。"); P('')
# ---------------- 2 training
G = [json.loads(l) for l in open(f'{R}/train/log.jsonl')] if os.path.exists(f'{R}/train/log.jsonl') else []; V = {}
if os.path.exists(f'{R}/train/val.jsonl'):
    for r in map(json.loads, open(f'{R}/train/val.jsonl')): V[r['step']] = r
if G:
    P('## 2 训练过程'); P('')
    P(f"{len(G)} 次更新，每次 = 一条训练流的全部题（平均 {np.mean([x['nq'] for x in G]):.1f} 题）；作业 {'、'.join(sorted(set(x['job'] for x in G)))}；GPU {'、'.join(sorted(set(x['gpu'].replace('NVIDIA ', '') for x in G)))}；每次更新平均 {np.mean([x['sec'] for x in G]):.2f} 秒。验证 = 20 条验证流（匹配预算）、去重后 {V[max(V)]['n'] if V else '–'} 题、原选项顺序、逐题读。"); P('')
    P('| 更新 | 交叉熵（读本视频片段） | KL（读别的视频片段 ‖ 不读） | 训练题答对率：本 / 别 / 不读 | 门的绝对值最大（各层） | 门的平均（各层） | 验证答对：本 / 别 / 不读 | 验证 本 − 别 |'); P('|---|---|---|---|---|---|---|---|')
    for s in sorted(V):
        w = [x for x in G if s - 50 < x['step' if 'step' in x else 'upd'] <= s]; v = V[s]; g = np.array(v['gate'])
        a = (f"{np.mean([x['ce'] for x in w]):.3f} | {np.mean([x['kl'] for x in w]):.4f} | {sum(x['own'] for x in w) / sum(x['nq'] for x in w):.3f} / {sum(x['other'] for x in w) / sum(x['nq'] for x in w):.3f} / {sum(x['none'] for x in w) / sum(x['nq'] for x in w):.3f}" if w else '– | – | –')
        P(f"| {s} | {a} | {' '.join('%.2f' % x for x in np.abs(g).max(1))} | {' '.join('%+.2f' % x for x in g.mean(1))} | {v['own']} / {v['other']} / {v['none']} | {v['own_minus_other']:+d} |")
    P('')
    if os.path.exists(f'{R}/train/selected.json'): sj = json.load(open(f'{R}/train/selected.json')); P(f"验证最好的一步（按 本 − 别，并列看本视频答对数）：第 {sj['best_step']} 次更新（本 − 别 {sj['best_diff']:+d}，本视频 {sj['best_own']}）；最后一步 第 {sj['final_step']} 次（{sj['final_diff']:+d}，{sj['final_own']}）。" + ('两者不同，评测另加一行。' if sj['best_step'] != sj['final_step'] else '两者相同。')); P('')
    gf = np.array(V[max(V)]['gate']); P('最后一步的门（行 = 第 3 / 7 / 11 / 15 / 19 / 23 层，列 = 8 个头）：'); P(''); P('| 层 | ' + ' | '.join(f'头 {h}' for h in range(gf.shape[1])) + ' |'); P('|---|' + '---|' * gf.shape[1])
    for j, li in enumerate((3, 7, 11, 15, 19, 23)): P(f'| {li} | ' + ' | '.join('%+.3f' % x for x in gf[j]) + ' |')
    P('')
# ---------------- generic read tables
def tables(Q1, cl, names, r0n, title_n, d152=None, d131=None, tasks=None, EST=None, tag='', dist=None):
    ids = list(Q1); n = len(ids); bt = Boot(cl); GN = [g for g in names if g != 'c0.2']
    for avg, title in ((False, '原选项顺序（主数）'), (True, '各种选项顺序分数相加')):
        X = {}
        for w in [r0n, 'masked_none'] + [f'{g}:{s}' for g in names for s in ('own', 'other')] + [f'masked_{g}:{s}' for g in GN for s in ('own', 'other')]:
            X[w] = np.array([right(Q1[i]['lg'], Q1[i]['gt'], w, avg, Q1[i].get('n', 4)) for i in ids])
        r0 = X[r0n]; P(f'### {title}'); P(''); P(f"只用细节库（不放片段区）：{r0.sum()} / {n}。遮掉细节库、不放片段：{X['masked_none'].sum()} / {n}。"); P('')
        P('| 门 | 本视频 | 别的视频 | 本视频 − 只用细节库 | 别的视频 − 只用细节库 | 本视频 − 别的视频 | 本对别错 / 本错别对 |'); P('|---|---|---|---|---|---|---|')
        for g in names:
            a, b = X[f'{g}:own'], X[f'{g}:other']
            if EST is not None: EST[(tag, avg, g)] = (bt(a - r0), bt(a - b))
            P(f"| {GNAME[g]} | {a.sum()} | {b.sum()} | {f3(bt(a - r0))} | {f3(bt(b - r0))} | {f3(bt(a - b))} | {int(((a == 1) & (b == 0)).sum())} / {int(((a == 0) & (b == 1)).sum())} |")
        P('')
        for g in GN:
            a, b, a2, b2 = X[f'{g}:own'], X[f'{g}:other'], X['c0.2:own'], X['c0.2:other']
            if EST is not None: EST[(tag, avg, g, 'vs')] = bt((a - b) - (a2 - b2))
            P(f"{GNAME[g]} 减 固定门 0.2：本视频 {f3(bt(a - a2))}；别的视频 {f3(bt(b - b2))}；（本 − 别）{f3(bt((a - b) - (a2 - b2)))}。")
        P('')
        P('相对只用细节库，答对的题怎么变（细节库错→对 / 细节库对→错）：' + '；'.join(f"{GNAME[g]} 本视频 {int(((r0 == 0) & (X[f'{g}:own'] == 1)).sum())} / {int(((r0 == 1) & (X[f'{g}:own'] == 0)).sum())}，别的视频 {int(((r0 == 0) & (X[f'{g}:other'] == 1)).sum())} / {int(((r0 == 1) & (X[f'{g}:other'] == 0)).sum())}" for g in names) + '。'); P('')
        mn = X['masked_none']; P('诊断：遮掉细节库，只留片段区（训出的门）'); P(''); P('| 门 | 不放片段 | 本视频 | 别的视频 | 本视频 − 不放片段 | 本视频 − 别的视频 | 本对别错 / 本错别对 |'); P('|---|---|---|---|---|---|---|')
        for g in GN:
            a, b = X[f'masked_{g}:own'], X[f'masked_{g}:other']; P(f"| {GNAME[g]} | {mn.sum()} | {a.sum()} | {b.sum()} | {f3(bt(a - mn))} | {f3(bt(a - b))} | {int(((a == 1) & (b == 0)).sum())} / {int(((a == 0) & (b == 1)).sum())} |")
        P('')
        if d152 is not None:
            P(f'细节库答错的题（主定义：ovo-123 里只用细节库、原选项顺序答错的 {d152.sum()} 题；第二列：四种顺序相加后答错的 {d131.sum()} 题）。本作业只用细节库在这两组题上答对 {int((r0 * d152).sum())} / {int((r0 * d131).sum())}。这些题是按“细节库答错”挑的，读法一变就会翻对一批，所以看本视频对别的视频。'); P('')
            P('| 门 | 152 题：本 / 别 答对 | 152 题：本 − 别 | 131 题：本 / 别 答对 | 131 题：本 − 别 |'); P('|---|---|---|---|---|')
            for g in names + [f'masked_{g}' for g in GN]:
                a, b = X[f'{g}:own'], X[f'{g}:other']; nm_ = GNAME[g] if g in GNAME else '遮掉细节库 + ' + GNAME[g[7:]]
                P(f"| {nm_} | {int((a * d152).sum())} / {int((b * d152).sum())} | {f3(bt(a - b, d152))} | {int((a * d131).sum())} / {int((b * d131).sum())} | {f3(bt(a - b, d131))} |")
            P('')
        if tasks is not None:
            P('按题型（答对题数）：'); P(''); P('| 题型 | 题数 | 只用细节库 | ' + ' | '.join(f'{GNAME[g]}：本 / 别' for g in names) + ' |'); P('|---|---|---|' + '---|' * len(names))
            for t in sorted(set(tasks)):
                k = np.array(tasks) == t; P(f"| {t} | {int(k.sum())} | {int(r0[k].sum())} | " + ' | '.join(f"{int(X[f'{g}:own'][k].sum())} / {int(X[f'{g}:other'][k].sum())}" for g in names) + ' |')
            P('')
        if dist is not None and not avg:
            dd = np.array(dist); P('按证据离视频流末尾的距离（答对题数；原选项顺序）：'); P(''); P('| 证据离末尾 | 题数 | 只用细节库 | ' + ' | '.join(f'{GNAME[g]}：本 / 别' for g in names) + ' | ' + ' | '.join(f'遮掉细节库 + {GNAME[g]}：本 / 别' for g in GN) + ' |'); P('|---|---|---|' + '---|' * (len(names) + len(GN)))
            for nm_, k in (('60 秒以内', dd <= 60), ('60–600 秒', (dd > 60) & (dd <= 600)), ('600 秒以上', dd > 600)):
                P(f"| {nm_} | {int(k.sum())} | {int(r0[k].sum())} | " + ' | '.join(f"{int(X[f'{g}:own'][k].sum())} / {int(X[f'{g}:other'][k].sum())}" for g in names) + ' | ' + ' | '.join(f"{int(X[f'masked_{g}:own'][k].sum())} / {int(X[f'masked_{g}:other'][k].sum())}" for g in GN) + ' |')
            P('')
    return ids
GI = (VL[0]['gates'] if VL else {}); GNAME = {'c0.2': '固定门 0.2'}; EST = {}
for g in GI: GNAME[g] = f"训出的门（{'最后一步' if g == 'final' else '验证最好的一步'}，第 {GI[g]['step']} 次更新）"
NAMES = ['c0.2'] + list(GI)
if QL:
    Q1 = {i: r[0] for i, r in QL.items()}; ids = sorted(Q1, key=int); Q1 = {i: Q1[i] for i in ids}; vids = sorted(set(Q1[i]['video'] for i in ids)); cl = [vids.index(Q1[i]['video']) for i in ids]
    DS, _ = loadq(f'{B}/results/r123/lvb/*.jsonl'); D152 = np.array([int(int(np.argmax(DS[i][0]['lg']['r0@o0'])) != DS[i][0]['gt']) for i in ids]); D131 = np.array([1 - right(DS[i][0]['lg'], DS[i][0]['gt'], 'r0', True) for i in ids])
    P(f"## 3 LVBench {len(ids)} 题、{len(vids)} 个视频，完整系统（细节库 8K + 片段区每层 512 条，合并成 {min(v['G'] for v in VL)}–{max(v['G'] for v in VL)} 组）"); P('')
    P(f"作业 {'、'.join(sorted(set(v['job'] for v in VL)))}；GPU {'、'.join(sorted(set(v['gpu'].replace('NVIDIA ', '') for v in VL)))}。“本视频”= 片段区里是本视频各 30 秒段写出的条目；“别的视频”= 换成另一个视频的段写出的条目。片段区单独做 softmax，再乘门加到细节库的读上。区间按 20 个视频。"); P('')
    tables(Q1, cl, NAMES, 'r0', len(ids), D152, D131, [Q1[i]['task'] for i in ids], EST, 'lvb')
# ---------------- validation
for tag, nm in (('matched', '匹配预算（主）'), ('k8', '8K（第二列）')):
    QV, VV = loadq(f'{R}/eval/val_{tag}/*.jsonl')
    if not QV: continue
    Q1 = {i: next((r for r in rs if r.get('is_target') == 1), rs[0]) for i, rs in sorted(QV.items())}; stems = sorted(set(r['stem'] for r in Q1.values())); cl = [stems.index(Q1[i]['stem']) for i in Q1]
    P(f"## 4{'a' if tag == 'matched' else 'b'} 验证流 {len(VV)} 条，{sum(len(v) for v in QV.values())} 次提问 → 去重 {len(Q1)} 题（{len(stems)} 个源视频聚类）：{nm}"); P('')
    P(f"细节库预算：{'、'.join(f'{b}: {c} 条' for b, c in sorted(collections.Counter(v['bud'] for v in VV).items()))}；保留比例 {mr([v['kept_share'] for v in VV])}；选项数不是 4 的题 {sum(r.get('n', 4) != 4 for r in Q1.values())} 道（按各自的选项数轮换）。"); P('')
    tables(Q1, cl, NAMES, 'r0', len(Q1), EST=EST, tag='val_' + tag, dist=[Q1[i]['dist'] for i in Q1])
# ---------------- checks
P('## 5 核对'); P('')
sm = [v['smoke'] for v in VL if v.get('smoke')]
if sm: P(f"- LVBench 每个作业第一个视频：门为 0 时带片段区的读数与只用细节库逐位相同 {'、'.join(s['gate0_section_equals_r0'] for s in sm)}。")
for tag in ('matched', 'k8'):
    _, VV = loadq(f'{R}/eval/val_{tag}/*.jsonl'); s2 = [v['smoke'] for v in VV if v.get('smoke')]
    if s2: P(f"- 验证（{tag}）第一条流：同样的检查 {'、'.join(s['gate0_section_equals_r0'] for s in s2)}。")
if QL:
    Q7, _ = loadq(f'{B}/results/r127/lvb/*.jsonl'); P('- 与 ovo-127 对照（同样的权重和设置，不同作业；原选项顺序）：'); P(''); P('| 读法 | ovo-127 答对 | 本作业答对 | 选的选项相同的题数 |'); P('|---|---|---|---|')
    for a, b, nm in (('r0', 'r0', '只用细节库'), ('g0.2:N:own', 'c0.2:own', '固定门 0.2，本视频'), ('g0.2:N:other', 'c0.2:other', '固定门 0.2，别的视频')):
        x = sum(right(Q7[i][0]['lg'], Q7[i][0]['gt'], a, False) for i in ids); y = sum(right(Q1x['lg'], Q1x['gt'], b, False) for Q1x in (QL[i][0] for i in ids)); same = sum(int(np.argmax(Q7[i][0]['lg'][a + '@o0'])) == int(np.argmax(QL[i][0]['lg'][b + '@o0'])) for i in ids)
        P(f'| {nm} | {x} | {y} | {same} / {len(ids)} |')
    P(''); T = {k: sum(v['sec'].get(k, 0) for v in VL) for k in ('stream', 'reads_full', 'reads_masked')}; P(f"- LVBench 用时（各视频相加）：视频流 {T['stream']:.0f} 秒，完整系统读数 {T['reads_full']:.0f} 秒，遮掉细节库的读数 {T['reads_masked']:.0f} 秒，合计 {sum(v['total'] for v in VL):.0f} 秒。"); P('')
# ---------------- frozen reading
if ('lvb', False, 'final') in EST:
    P('## 6 事先写定的读法（sha f612f116d2fc）'); P('')
    e0, e1 = EST[('lvb', False, 'final')]; c0, c1 = EST[('lvb', False, 'c0.2')]; vs = EST[('lvb', False, 'final', 'vs')]
    P(f"- 训出的门（最后一步），LVBench 原选项顺序：本 − 别 {f3(e1)}；本 − 只用细节库 {f3(e0)}。固定门 0.2：本 − 别 {f3(c1)}。训出的门减固定门（本 − 别）：{f3(vs)}。")
    helps = e1[0] >= 8 and e1[1] > 0 and e0[0] >= 5; part = vs[0] > 0
    P(f"- 门槛：本 − 别 ≥ +8 且区间下端高于 0，并且 本 − 只用细节库 ≥ +5 → {'满足' if helps else '不满足'}；本 − 别 比固定门 0.2 高 → {'是' if part else '否'}。标签：**{'有用' if helps else '部分' if part else '否'}**。"); P('')
open(f'{R}/an128_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
