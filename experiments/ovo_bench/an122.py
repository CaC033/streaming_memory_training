"""ovo-122 summary (the report copies these tables). Inputs: results/r122/eval/<arm>_<pct>_{lvb,val,trainq}.jsonl and _cap.json (m122.py, final
update; optional <arm>_<pct>_best), results/r122/<arm>_<pct>/{log,val}.jsonl and checks.json, results/r122/data_info_*.json; detail store =
results/r113/lvb/<video>.jsonl (kind q, wrong if argmax(lg['carved_none']) != gt); WeMM cosine = results/r108/a108_perq.csv (set lvb, storage 30s,
K_own == 1); reference = results/r118/eval/L_final_*.jsonl (ovo-118 arm L, its own job). Question-only read: taken from the L_100 job (it does not
depend on trained weights). Order-averaged = the 4 cyclic option orders' scores summed per option, then argmax. 95% intervals: bootstrap over
video clusters (LVBench 20 videos, validation 61), seed 122, 5,000 draws."""
import json, glob, os, csv, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r122'; L = []; P = L.append
AN = dict(L='只训 LoRA（投影层冻结）', PC='投影层 + LoRA 一起训，加描述损失'); RUNS = [(a, p) for a in ('L', 'PC') for p in (25, 50, 100)]
def loadq(f): return {str(r['id']): r for r in map(json.loads, open(f)) if r.get('kind') == 'q'} if os.path.exists(f) else None
def meta(f): return next((r for r in map(json.loads, open(f)) if r.get('kind') == 'meta'), {}) if os.path.exists(f) else {}
def right(lg, gt, n, w, avg):
    if not avg: return int(int(np.argmax(lg[f'{w}@o0'])) == gt)
    s = np.zeros(n)
    for k in range(n):
        sc = lg[f'{w}@o{k}']
        for p in range(n): s[(p + k) % n] += sc[p]
    return int(int(np.argmax(s)) == gt)
f3 = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
def jl(f):
    d = {}
    if os.path.exists(f):
        for r in map(json.loads, open(f)): d[r['step']] = r
    return [d[k] for k in sorted(d)]
def bstep(a, p):
    v = {r['step']: r for r in jl(f'{R}/{a}_{p}/val.jsonl') if r['step'] > 0}; return max(v, key=lambda s: (v[s]['own'], s)) if v else 0
TAGS = [(f'{a}_{p}', f'{AN[a]}，{p}% 题，最后一步') for a, p in RUNS]; TAGS += [(f'{a}_{p}_best', f'{AN[a]}，{p}% 题，验证最好的一步（第 {bstep(a, p)} 次更新）') for a, p in RUNS if os.path.exists(f'{R}/eval/{a}_{p}_best_lvb.jsonl')]
have = [t for t, _ in TAGS if os.path.exists(f'{R}/eval/{t}_lvb.jsonl')]
P('# ovo-122 汇总（an122.py 输出）'); P(''); P(f"已有评测结果的训练：{'、'.join(have) if have else '无'}"); P('')
# ---------------- 1 subsets
P('## 1 训练题子集（按视频嵌套取；固定种子 122）'); P(''); P('| 题量 | 训练题数 | 占 2,221 题的比例 | 有题的视频数 | 可用作“别的视频”的视频数（含无题的） | 这些视频的 30 秒片段数 | 证据段数为 1 / 2 / 3 以上的题数 |'); P('|---|---|---|---|---|---|---|')
for p in (25, 50, 100):
    fs = [f for f in (f'{R}/data_info_L_{p}.json', f'{R}/data_info_PC_{p}.json') if os.path.exists(f)]
    if not fs: continue
    s = json.load(open(fs[0]))['subset']; ne = {int(k): v for k, v in s['n_ev'].items()}
    P(f"| {p}% | {s['questions']} | {s['share_of_questions']:.3f} | {s['question_videos']} | {s['pool_videos']} | {s['pool_segments']} | {ne.get(1, 0)} / {ne.get(2, 0)} / {sum(v for k, v in ne.items() if k >= 3)} |")
P('')
# ---------------- 2 training
P('## 2 训练过程'); P(''); P('| 训练 | 作业 / GPU | 每次更新秒数 | 读本段的交叉熵：第 1–100 次 / 第 901–1000 次 | 读别的段与只给问题的 KL：第 901–1000 次 | 描述交叉熵：第 1–100 次 / 第 901–1000 次 | 训练批上答对率（第 901–1000 次）：读本段 / 读别的段 / 只给问题 |'); P('|---|---|---|---|---|---|---|')
LOG = {}; VAL = {}
for a, p in RUNS:
    G = jl(f'{R}/{a}_{p}/log.jsonl'); LOG[(a, p)] = G; VAL[(a, p)] = {r['step']: r for r in jl(f'{R}/{a}_{p}/val.jsonl')}
    if not G: continue
    h, t = G[:100], G[-100:]; ds = (f"{np.mean([x['desc'] for x in h]):.3f} / {np.mean([x['desc'] for x in t]):.3f}" if 'desc' in G[0] else '–')
    P(f"| {a}，{p}% | {'、'.join(sorted(set(x['job'] for x in G)))} / {'、'.join(sorted(set(x['gpu'].replace('NVIDIA ', '') for x in G)))} | {np.mean([x['sec'] for x in G]):.2f} | {np.mean([x['ce'] for x in h]):.3f} / {np.mean([x['ce'] for x in t]):.3f} | {np.mean([x['kl'] for x in t]):.4f} | {ds} | "
      f"{sum(x['own'] for x in t) / (len(t) * 16):.3f} / {sum(x['other'] for x in t) / (len(t) * 16):.3f} / {sum(x['none'] for x in t) / (len(t) * 16):.3f} |（共 {len(G)} 次更新）")
P(''); P('作业内验证（209 题、原选项顺序、逐题读）：读本视频的证据段 / 读别的视频的段（只给问题见最右一列）'); P('')
V118 = {r['step']: r for r in jl(f'{B}/results/r118/L/val.jsonl')}
P('| 更新 | ' + ' | '.join(f'{a} {p}%' for a, p in RUNS) + ' | ovo-118 版本 L（旧作业） | 只给问题 |'); P('|' + '---|' * (len(RUNS) + 3))
for s in range(0, 1001, 100):
    nn = sorted({v[s]['none'] for v in VAL.values() if s in v})
    P(f'| {s} | ' + ' | '.join((f"{VAL[k][s]['own']} / {VAL[k][s]['other']}" if s in VAL[k] else '–') for k in RUNS) + f" | {V118[s]['own']} / {V118[s]['other']} | " + ('、'.join(map(str, nn)) if nn else '–') + ' |')
P(''); BEST = {}
P('最后一步与验证最好的一步（按读本视频的证据段答对数）：'); P(''); P('| 训练 | 最后一步 | 最好的一步（更新次数） | 差 | 是否另评测最好的检查点（差 ≥ 5） |'); P('|---|---|---|---|---|')
for k in RUNS:
    v = VAL[k]
    if 1000 not in v: continue
    bs = max((s for s in v if s > 0), key=lambda s: (v[s]['own'], s)); BEST[k] = (bs, v[bs]['own'] - v[1000]['own'])
    P(f"| {k[0]}，{k[1]}% | {v[1000]['own']} | {v[bs]['own']}（{bs}） | {v[bs]['own'] - v[1000]['own']:+d} | {'是' if v[bs]['own'] - v[1000]['own'] >= 5 else '否'} |")
P('')
# ---------------- detail store / WeMM
DS = {}
for f in sorted(glob.glob(f'{B}/results/r113/lvb/*.jsonl')): DS.update(loadq(f))
WM = {str(r['qid']) for r in csv.DictReader(open(f'{B}/results/r108/a108_perq.csv')) if r['set'] == 'lvb' and r['storage'] == '30s' and float(r['K_own']) == 1.0}
REF = {S: loadq(f'{B}/results/r118/eval/L_final_{S}.jsonl') for S in ('lvb', 'val')}
RES = {}
def tg(t): return t if t in ('entity recognition', 'event understanding') else '其他题型'
for S, title, ck, sec in (('lvb', 'LVBench 314 题（20 个视频；证据片段写在最前、问题紧跟其后；逐题读）', 'video', '3'), ('val', '验证 209 题（61 个视频聚类；同样的读法）', 'stem', '4')):
    Q = {t: loadq(f'{R}/eval/{t}_{S}.jsonl') for t, _ in TAGS}; Q = {t: q for t, q in Q.items() if q}
    if not Q: continue
    NQ = Q.get('L_100') or REF[S]; nsrc = 'L_100 作业' if 'L_100' in Q else 'ovo-118 的旧作业（L_100 尚未完成）'
    ids = sorted(next(iter(Q.values()))); r0 = next(iter(Q.values())); cls = sorted({r0[i][ck] for i in ids}); cl = np.array([cls.index(r0[i][ck]) for i in ids]); NS = len(cls); Wt = np.random.default_rng(122).multinomial(NS, [1 / NS] * NS, size=5000)
    def est(v, m=None, cl=cl, NS=NS, Wt=Wt):
        v_ = np.asarray(v, float) * (1 if m is None else m); return (v_.sum(), *np.percentile(Wt @ np.bincount(cl, weights=v_, minlength=NS), [2.5, 97.5]))
    P(f'## {sec} {title}'); P(''); P(f'只给问题的读法与训练出的权重无关，取自 {nsrc}。' + ('“ovo-118 版本 L（旧作业）”一行是 ovo-118 当时的评测文件，作对照。' if REF[S] else '')); P('')
    if S == 'lvb':
        wrong = np.array([int(int(np.argmax(DS[i]['lg']['carved_none'])) != DS[i]['gt']) for i in ids], float); okm = 1 - wrong; wm = np.array([float(i in WM) for i in ids]) * wrong; task = np.array([tg(r0[i]['task']) for i in ids])
        P(f'细节库（ovo-113 划出片段预算、不读片段的读法，原选项顺序）答错 {int(wrong.sum())} 题、答对 {int(okm.sum())} 题；其中“细节库答错且 WeMM 余弦答对”{int(wm.sum())} 题。'); P('')
    for avg in (True, False):
        P(f"### {'4 种选项顺序平均后' if avg else '原选项顺序'}"); P(''); X = {}
        rows = ([('ref', 'ovo-118 版本 L（旧作业）', REF[S])] if REF[S] else []) + [(t, n, Q[t]) for t, n in TAGS if t in Q]
        for t, n, q in rows:
            X[t] = {w: np.array([right((q[i]['lg'] if (w != 'none' or 'none@o0' in q[i]['lg']) else NQ[i]['lg']), q[i]['gt'], q[i]['n_opt'], w, avg) for i in ids], float) for w in ('none', 'own', 'other')}
        RES[(S, avg)] = X
        if S == 'lvb':
            P('| 训练 | 只给问题 | 读本视频的证据段 | 读别的视频的段 | 本 − 别 [95% 区间] | 细节库答错的 159 题：本 / 别 | 其上 本 − 别 [95% 区间] | 细节库答对的 155 题：本 / 别 | 其上 本 − 别 [95% 区间] | 细节库答错且 WeMM 余弦答对的 83 题：本 / 别 |'); P('|' + '---|' * 10)
            for t, n, q in rows:
                x = X[t]; d = x['own'] - x['other']
                P(f"| {n} | {int(x['none'].sum())} | {int(x['own'].sum())} | {int(x['other'].sum())} | {f3(est(d))} | {int((x['own'] * wrong).sum())} / {int((x['other'] * wrong).sum())} | {f3(est(d, wrong))} | {int((x['own'] * okm).sum())} / {int((x['other'] * okm).sum())} | {f3(est(d, okm))} | {int((x['own'] * wm).sum())} / {int((x['other'] * wm).sum())} |")
            P(''); P('题量之间的变化（同一版本、同一批题配对）：'); P(''); P('| 版本 | 比较 | 全部 314 题：读本视频 [95% 区间] | 全部 314 题：本 − 别 | 细节库答错的 159 题：读本视频 | 细节库答错的 159 题：本 − 别 | 细节库答对的 155 题：读本视频 | 细节库答对的 155 题：本 − 别 |'); P('|' + '---|' * 8)
            for a, sfx, nm in (('L', '', 'L，最后一步'), ('PC', '', 'PC，最后一步'), ('PC', '_best', 'PC，验证最好的一步')):
                for hi, lo in ((100, 25), (50, 25), (100, 50)):
                    if f'{a}_{hi}{sfx}' in X and f'{a}_{lo}{sfx}' in X:
                        o = X[f'{a}_{hi}{sfx}']['own'] - X[f'{a}_{lo}{sfx}']['own']; dd = o - (X[f'{a}_{hi}{sfx}']['other'] - X[f'{a}_{lo}{sfx}']['other'])
                        P(f"| {nm} | {hi}% − {lo}% | {f3(est(o))} | {f3(est(dd))} | {f3(est(o, wrong))} | {f3(est(dd, wrong))} | {f3(est(o, okm))} | {f3(est(dd, okm))} |")
            P(''); P('两个版本之间（PC − L，同一题量、同一批题配对）：'); P(''); P('| 题量 | 全部 314 题：读本视频 [95% 区间] | 全部 314 题：读别的视频 | 全部 314 题：本 − 别 | 细节库答错的 159 题：读本视频 | 细节库答错的 159 题：本 − 别 |'); P('|' + '---|' * 6)
            for p in (25, 50, 100):
                if f'L_{p}' in X and f'PC_{p}' in X:
                    o = X[f'PC_{p}']['own'] - X[f'L_{p}']['own']; ot = X[f'PC_{p}']['other'] - X[f'L_{p}']['other']
                    P(f"| {p}% | {f3(est(o))} | {f3(est(ot))} | {f3(est(o - ot))} | {f3(est(o, wrong))} | {f3(est(o - ot, wrong))} |")
            P(''); P('按题型（每格：读本视频 / 读别的视频 / 差）：'); P(''); TS = ['entity recognition', 'event understanding', '其他题型']
            P('| 训练 | ' + ' | '.join(f"细节库答错，{t}（{int(((task == t) * wrong).sum())} 题）" for t in TS) + ' | ' + ' | '.join(f"细节库答对，{t}（{int(((task == t) * okm).sum())} 题）" for t in TS) + ' |'); P('|' + '---|' * 7)
            for t, n, q in rows:
                x = X[t]; cells = []
                for m0 in (wrong, okm):
                    for tt in TS:
                        m = (task == tt) * m0; cells.append(f"{int((x['own'] * m).sum())} / {int((x['other'] * m).sum())} / {int(((x['own'] - x['other']) * m).sum()):+d}")
                P(f'| {n} | ' + ' | '.join(cells) + ' |')
            P('')
        else:
            P('| 训练 | 只给问题 | 读本视频的证据段 | 读别的视频的段 | 本 − 别 [95% 区间] | 本 − 只给问题 [95% 区间] |'); P('|' + '---|' * 6)
            for t, n, q in rows:
                x = X[t]; P(f"| {n} | {int(x['none'].sum())} | {int(x['own'].sum())} | {int(x['other'].sum())} | {f3(est(x['own'] - x['other']))} | {f3(est(x['own'] - x['none']))} |")
            P(''); P('题量之间的变化（读本视频的证据段 / 本 − 别）：' + '；'.join(f"{a} {hi}% − {lo}%：{f3(est(X[f'{a}_{hi}']['own'] - X[f'{a}_{lo}']['own']))} / {f3(est((X[f'{a}_{hi}']['own'] - X[f'{a}_{hi}']['other']) - (X[f'{a}_{lo}']['own'] - X[f'{a}_{lo}']['other'])))}" for a in ('L', 'PC') for hi, lo in ((100, 25), (50, 25)) if f'{a}_{hi}' in X and f'{a}_{lo}' in X)); P('')
    if S == 'lvb': EST = est; WRONG = wrong
    P(f"（{len(ids)} 题，{NS} 个视频聚类；评测作业：" + '、'.join(f"{t} {meta(f'{R}/eval/{t}_{S}.jsonl').get('job', '?')}" for t, _ in TAGS if t in Q) + '）'); P('')
# ---------------- 5 train vs validation
P('## 5 训练题与验证题的差距（原选项顺序、逐题读；训练题 = 25% 子集里固定的 200 题，三种题量都训练过它们）'); P('')
P('| 训练 | 200 道训练题：读本段 / 读别的训练视频的段 / 只给问题 | 训练题读本段答对率 | 验证 209 题读本视频证据段答对率 | 差距（训练 − 验证，百分点） | 训练题：本 − 别 | 验证题：本 − 别 |'); P('|---|---|---|---|---|---|---|')
for t, n in TAGS:
    q = loadq(f'{R}/eval/{t}_trainq.jsonl'); v = RES.get(('val', False), {}).get(t)
    if not q or v is None: continue
    c = {w: sum(int(int(np.argmax(r['lg'][f'{w}@o0'])) == r['gt']) for r in q.values()) for w in ('own', 'other', 'none')}; nq = len(q); va = v['own'].mean(); vo = v['other'].mean()
    P(f"| {n} | {c['own']} / {c['other']} / {c['none']} | {c['own'] / nq:.3f} | {va:.3f} | {100 * (c['own'] / nq - va):+.1f} | {100 * (c['own'] - c['other']) / nq:+.1f} 个百分点 | {100 * (va - vo):+.1f} 个百分点 |")
P('')
# ---------------- 6 caption
P('## 6 描述对齐（ovo-104 验证 400 组，描述的交叉熵，越低越好）'); P(''); P('| 训练 | 写本段 | 写别的视频的段 | 本段更低的组数 / 400 |'); P('|---|---|---|---|')
for t, n in TAGS:
    f = f'{R}/eval/{t}_cap.json'
    if os.path.exists(f): c = json.load(open(f)); P(f"| {n} | {c['ce_own']:.3f} | {c['ce_other']:.3f} | {c['own_lt_other']} |")
P(''); P('（ovo-118 报告里：训练前 2.104 / 2.580 / 398；只训 LoRA 2.123 / 2.366 / 396；投影层 + LoRA 不带描述损失 2.502 / 2.579 / 333。）'); P('')
# ---------------- 7 checks
P('## 7 核对项'); P('')
if ('lvb', True) in RES and 'L_100' in RES[('lvb', True)] and 'ref' in RES[('lvb', True)]:
    a, b = RES[('lvb', True)]['L_100'], RES[('lvb', True)]['ref']; P(f"- L 100% 是 ovo-118 版本 L 的重跑：LVBench 换序平均（只给问题 / 本 / 别）本次 {int(a['none'].sum())} / {int(a['own'].sum())} / {int(a['other'].sum())}，ovo-118 当时 {int(b['none'].sum())} / {int(b['own'].sum())} / {int(b['other'].sum())}；逐题读本视频的对错不同的题 {int((a['own'] != b['own']).sum())} 道。")
if ('val', True) in RES and 'L_100' in RES[('val', True)] and 'ref' in RES[('val', True)]:
    a, b = RES[('val', True)]['L_100'], RES[('val', True)]['ref']; P(f"- 验证换序平均：本次 {int(a['none'].sum())} / {int(a['own'].sum())} / {int(a['other'].sum())}，ovo-118 当时 {int(b['none'].sum())} / {int(b['own'].sum())} / {int(b['other'].sum())}。")
G, G8 = LOG.get(('L', 100)), jl(f'{B}/results/r118/L/log.jsonl')
if G and G8: n_ = min(len(G), len(G8)); P(f"- L 100% 与 ovo-118 版本 L 的训练记录（前 {n_} 次更新）：读本段交叉熵逐次之差的最大绝对值 {max(abs(G[i]['ce'] - G8[i]['ce']) for i in range(n_)):.4f}，平均绝对值 {np.mean([abs(G[i]['ce'] - G8[i]['ce']) for i in range(n_)]):.4f}；前 100 次的平均交叉熵 {np.mean([x['ce'] for x in G[:100]]):.4f} 对 {np.mean([x['ce'] for x in G8[:100]]):.4f}。")
for p in (25, 50, 100):
    f = f'{R}/PC_{p}/checks.json'
    if os.path.exists(f): c = json.load(open(f)); P(f"- PC {p}%（作业 {c['job']}）训练前的描述损失核对（第 1 批 16 个 Vript 片段）：成批算 {c['desc_ce_batched_mean']:.4f}，逐个算（m104lib.desc_ce）{c['desc_ce_one_by_one_mean']:.4f}，逐个样本最大差 {c['batched_vs_one_by_one_maxdiff']:.4f}；带梯度与不带梯度最大差 {c['batched_grad_vs_nograd_maxdiff']:.4f}；目标平均 {c['target_tokens_mean']:.0f} 个 token。")
P('')
# ---------------- 8 frozen reading
P('## 8 事先写定的读法（E/frozen_first_tests.jsonl，sha b035eb4eb9e0）'); P('')
X = RES.get(('lvb', True), {})
for a in ('L', 'PC'):
    if f'{a}_100' in X and f'{a}_25' in X:
        o = X[f'{a}_100']['own'] - X[f'{a}_25']['own']; dd = o - (X[f'{a}_100']['other'] - X[f'{a}_25']['other']); e1 = EST(o); e2 = EST(dd, WRONG)
        verdict = '题多有用，值得扩大训练数据' if (e1[0] >= 10 and e2[0] >= 5) else ('在这个规模上不受题数限制' if e1[0] < 4 else '部分')
        P(f"- {a}（{AN[a]}），LVBench 换序平均，100% − 25%：全部 314 题读本视频的证据段 {f3(e1)}（{int(X[f'{a}_25']['own'].sum())} → {int(X[f'{a}_100']['own'].sum())}）；细节库答错的 159 题上“本 − 别” {f3(e2)} → {verdict}")
if all(f'PC_{p}_best' in X for p in (25, 100)):
    o = X['PC_100_best']['own'] - X['PC_25_best']['own']; dd = o - (X['PC_100_best']['other'] - X['PC_25_best']['other'])
    P(f"- 另列（不套用读法）：PC 取验证最好的一步，100% − 25%：全部 314 题读本视频的证据段 {f3(EST(o))}（{int(X['PC_25_best']['own'].sum())} → {int(X['PC_100_best']['own'].sum())}）；细节库答错的 159 题上“本 − 别” {f3(EST(dd, WRONG))}")
P('')
open(f'{R}/an122_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
