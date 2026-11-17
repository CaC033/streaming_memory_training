"""ovo-144 analysis -> results/r144/an144_out.md (the report copies these tables). Main metric = original option order correct (o0);
mean over the cyclic option orders = supplementary column. Full system: new LoRA own / other from results/r144/lvb (same job); detail store alone
(r0) and old B (ovo-126 LoRA) own / other from ovo-130 files results/r130/lvb (keys r0, g0.2:O:P:own|other); ovo-136 own (results/r136/lvb 'own')
listed as a second old-B own read. Single-segment: results/r144/eval/a144_{lvb,val}.jsonl vs ovo-126 results/r126/eval/a_{lvb,val}.jsonl.
Cross-job comparisons: difference and argmax agreement only. Clustered bootstrap by video (10,000 draws, seed 0, as an141.py)."""
import json, glob, os, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r144'; OUT = []
P = lambda *a: OUT.append(' '.join(str(x) for x in a))
def rdd(d):
    Q = {}; V = {}
    for f in glob.glob(f'{B}/{d}/*.jsonl'):
        for l in open(f):
            x = json.loads(l)
            if x.get('kind') == 'q': Q[x['id']] = x
            elif x.get('kind') == 'video': V[x['video']] = x
    return Q, V
def rdf(f): return {r['id']: r for r in map(json.loads, open(f)) if r.get('kind') == 'q'} if os.path.exists(f) else {}
am = lambda v: int(np.argmax(v))
def ok(x, k, o): v = x['lg'][f'{k}@o{o}']; return int(am(v) == (x['gt'] - o) % len(v))
def vec(sk, ids, orders=None):
    Q, k = sk; return np.array([np.mean([ok(Q[i], k, o) for o in (orders if orders is not None else range(len(Q[i]['lg'][f'{k}@o0'])))]) for i in ids])
def boot(d, v_, n=10000):
    u = sorted(set(v_)); ix = {w: [j for j, z in enumerate(v_) if z == w] for w in u}; S = np.array([d[ix[w]].sum() for w in u]); r = np.random.default_rng(0)
    b = S[r.integers(0, len(u), (n, len(u)))].sum(1); return float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
fm = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
def agree(a, b, ids): (Qa, ka), (Qb, kb) = a, b; return sum(int(am(Qa[i]['lg'][f'{ka}@o0']) == am(Qb[i]['lg'][f'{kb}@o0'])) for i in ids)
def first(sk, ids): Q, k = sk; return sum(int(am(Q[i]['lg'][f'{k}@o0']) == 0) for i in ids)
O0 = [0]; O4 = [0, 1, 2, 3]
P('# ovo-144 汇总（an144.py 输出）\n')
# ---------------- 1 full system
NX, NV = rdd('results/r144/lvb'); A0, _ = rdd('results/r130/lvb'); A6, _ = rdd('results/r136/lvb')
ids = sorted(A0); assert len(ids) == 314, len(ids); miss = [i for i in ids if i not in NX]; P(f'## 1 完整系统（细节库 8K + 片段区 ≤51 组，6 层，单独 softmax × 门 0.2，提示前缀状态写入），LVBench 314 题\n')
P(f'本作业题数 {len(ids) - len(miss)} / 314' + (f'（缺 {len(miss)} 题，下面只用已有的题）' if miss else '') + '；作业 ' + '、'.join(sorted({f"{x['job']}（{x['gpu'].replace('NVIDIA ', '')}）" for x in NV.values()})) + '\n')
ids = [i for i in ids if i in NX]; vv = [A0[i]['video'] for i in ids]
R0 = (A0, 'r0'); BO, BX = (A0, 'g0.2:O:P:own'), (A0, 'g0.2:O:P:other'); B6 = (A6, 'own'); XO, XX = (NX, 'g0.2:X:P:own'), (NX, 'g0.2:X:P:other')
lab = lambda t: '新数据更好' if (t[0] >= 6 and t[1] > 0) else ('线索' if t[0] > 3 else '新旧没区别')
P('### 原选项顺序（主数）\n')
P('| 写入端 | 本视频片段答对 | 别的视频片段答对 | 本视频 − 别的视频 [95% 区间] | 本视频 − 只用细节库 | 选第 1 个显示选项（本视频 / 别的视频，次） | 本视频与别的视频选中选项相同 |'); P('|---|---|---|---|---|---|---|')
P(f'| 只用细节库（ovo-130 文件） | {vec(R0, ids, O0).sum():.0f} | – | – | – | {first(R0, ids)} | – |')
RES = {}
for nm, so, sx, same in (('旧 B：ovo-126 LoRA（ovo-130 文件）', BO, BX, True), ('新 LoRA：长视频题（本作业）', XO, XX, False)):
    t = boot(vec(so, ids, O0) - vec(sx, ids, O0), vv); RES[nm] = t; dr = vec(so, ids, O0) - vec(R0, ids, O0)
    sr = fm(boot(dr, vv)) + '（同一组作业）' if same else f'{dr.sum():+.0f}（跨作业，选中一致 {agree(so, R0, ids)}/{len(ids)}）'
    P(f'| {nm} | {vec(so, ids, O0).sum():.0f} | {vec(sx, ids, O0).sum():.0f} | {fm(t)} | {sr} | {first(so, ids)} / {first(sx, ids)} | {agree(so, sx, ids)}/{len(ids)} |')
P(f'\n旧 B 本视频的另一次读（ovo-136 文件 own）：{vec(B6, ids, O0).sum():.0f}，与 ovo-130 的旧 B 本视频选中一致 {agree(B6, BO, ids)}/{len(ids)}。\n')
P('跨作业（只报差和选中选项相同数，原顺序）：\n'); P('| 比较 | 差（题） | 选中选项相同 |'); P('|---|---|---|')
for nm, a, b in (('新 LoRA 本视频 − 旧 B 本视频（ovo-130）', XO, BO), ('新 LoRA 本视频 − 旧 B 本视频（ovo-136）', XO, B6), ('新 LoRA 别的视频 − 旧 B 别的视频（ovo-130）', XX, BX)):
    P(f'| {nm} | {vec(a, ids, O0).sum() - vec(b, ids, O0).sum():+.0f} | {agree(a, b, ids)}/{len(ids)} |')
t = RES['新 LoRA：长视频题（本作业）']; P(f'\n按写定的读法（sha 58cc3bdd4ac8）：新 LoRA 本视频 − 别的视频 {fm(t)} → “{lab(t)}”（旧 B 同读法 {fm(RES["旧 B：ovo-126 LoRA（ovo-130 文件）"])}）\n')
P('### 补充：每题选项循环挪 4 次取平均，用来看选项位置偏向\n')
P('| 写入端 | 本视频（4 顺序平均） | 别的视频（4 顺序平均） | 本视频 − 别的视频 [95% 区间] | 本视频 − 只用细节库 | 4 顺序下本视频选第 1 / 2 / 3 / 4 个显示选项（次） |'); P('|---|---|---|---|---|---|')
P(f'| 只用细节库（ovo-130 文件） | {vec(R0, ids, O4).sum():.1f} | – | – | – | – |')
for nm, so, sx, same in (('旧 B（ovo-130 文件）', BO, BX, True), ('新 LoRA（本作业）', XO, XX, False)):
    d4 = vec(so, ids, O4) - vec(sx, ids, O4); dr = vec(so, ids, O4) - vec(R0, ids, O4); c4 = collections.Counter(am(so[0][i]['lg'][f'{so[1]}@o{o}']) for i in ids for o in O4)
    P(f"| {nm} | {vec(so, ids, O4).sum():.1f} | {vec(sx, ids, O4).sum():.1f} | {fm(boot(d4, vv))} | {fm(boot(dr, vv)) if same else f'{dr.sum():+.1f}（跨作业）'} | {' / '.join(str(c4[j]) for j in range(4))} |")
# ---------------- 2 single segment
P('\n## 2 单段读（只给证据段，m126e 读法；新 = B2 + 本次 LoRA，旧 = ovo-126 文件 results/r126/eval/a_*.jsonl，跨作业）\n')
for S_, nmS in (('lvb', 'LVBench 314 题（20 个视频聚类）'), ('val', 'VideoMarathon 验证 209 题（按视频聚类）')):
    N = rdf(f'{R}/eval/a144_{S_}.jsonl'); Old = rdf(f'{B}/results/r126/eval/a_{S_}.jsonl')
    if not N: P(f'### {nmS}：本作业文件还没有\n'); continue
    I = sorted(N); assert set(I) == set(Old), (S_, len(I), len(Old)); vs = [N[i]['video'] for i in I]
    mt = next((r for r in map(json.loads, open(f'{R}/eval/a144_{S_}.jsonl')) if r.get('kind') == 'meta'), {})
    for title, orders in (('原选项顺序（主数）', O0), ('补充：每题选项循环挪 n 次取平均（LVBench n = 4；验证集按各题选项数），用来看选项位置偏向', None)):
        P(f'### {nmS}，{title}\n'); P('| 写入端 | 只看问题 | 读本视频证据段 | 读别的视频的段 | 本 − 别 [95% 区间] | 本 − 只看问题 [95% 区间] |'); P('|---|---|---|---|---|---|')
        for nm, Q in (('新 LoRA：长视频题（本作业）', N), ('旧 B：ovo-126 LoRA（ovo-126 文件）', Old)):
            o, x, z = vec((Q, 'own'), I, orders), vec((Q, 'other'), I, orders), vec((Q, 'none'), I, orders)
            P(f'| {nm} | {z.sum():.1f} | {o.sum():.1f} | {x.sum():.1f} | {fm(boot(o - x, vs))} | {fm(boot(o - z, vs))} |')
        P('')
    P(f"跨作业（原顺序）：读本视频 新 − 旧 {vec((N, 'own'), I, O0).sum() - vec((Old, 'own'), I, O0).sum():+.0f}（选中一致 {agree((N, 'own'), (Old, 'own'), I)}/{len(I)}）；读别的视频 新 − 旧 {vec((N, 'other'), I, O0).sum() - vec((Old, 'other'), I, O0).sum():+.0f}；只看问题 选中一致 {agree((N, 'none'), (Old, 'none'), I)}/{len(I)}。选第 1 个显示选项（读本视频）：新 {first((N, 'own'), I)}，旧 {first((Old, 'own'), I)}。（本作业 {mt.get('job')}，{str(mt.get('gpu')).replace('NVIDIA ', '')}）\n")
# ---------------- 3 training
def jl(f):
    d = {}
    if os.path.exists(f):
        for r in map(json.loads, open(f)): d[r['step']] = r
    return d
G = jl(f'{R}/L/log.jsonl'); V = jl(f'{R}/L/val.jsonl'); V2 = jl(f'{R}/L/val209.jsonl'); G6 = jl(f'{B}/results/r126/L/log.jsonl'); V6 = jl(f'{B}/results/r126/L/val.jsonl')
if G:
    P('## 3 训练过程（作业内验证，原选项顺序，逐题读）\n'); di = json.load(open(f'{R}/data_info.json')) if os.path.exists(f'{R}/data_info.json') else {}
    P(f"训练：{len(G)} 次更新 × 16 题；拟合题 {di.get('fit_questions')} 道（{di.get('fit_videos')} 个视频，约 {di.get('epochs_1000x16')} 轮；ovo-126 是 2,221 道 / 606 个视频，约 7.2 轮）；作业 {'、'.join(sorted({str(x['job']) for x in G.values()}))}；GPU {'、'.join(sorted({x['gpu'].replace('NVIDIA ', '') for x in G.values()}))}；每次更新平均 {np.mean([x['sec'] for x in G.values()]):.2f} 秒。\n")
    P('| 更新 | 读本段交叉熵：新 / ovo-126 | 读别的段与只看问题的 KL：新 / ovo-126 | 训练批上读本段答对率：新 / ovo-126 | 留出 175 题（本 / 别 / 只看问题）：新 | VideoMarathon 验证 209（本 / 别 / 只看问题）：新 / ovo-126 |'); P('|---|---|---|---|---|---|')
    for s in sorted(V):
        w = [G[k] for k in G if s - 100 < k <= s]; w6 = [G6[k] for k in G6 if s - 100 < k <= s]; v = V[s]; v2 = V2.get(s, {}); v6 = V6.get(s, {})
        c = (f"{np.mean([x['ce'] for x in w]):.3f} / {np.mean([x['ce'] for x in w6]):.3f} | {np.mean([x['kl'] for x in w]):.4f} / {np.mean([x['kl'] for x in w6]):.4f} | {sum(x['own'] for x in w) / (16 * len(w)):.3f} / {sum(x['own'] for x in w6) / (16 * len(w6)):.3f}") if w and w6 else '– | – | –'
        P(f"| {s} | {c} | {v['own']} / {v['other']} / {v['none']} | {v2.get('own')} / {v2.get('other')} / {v2.get('none')} ↔ {v6.get('own')} / {v6.get('other')} / {v6.get('none')} |")
    if os.path.exists(f'{R}/selected.json'): sj = json.load(open(f'{R}/selected.json')); P(f"\n留出 175 题上验证最好的一步：第 {sj['best_step']} 次更新（读本视频答对 {sj['best_own']}），最后一步 {sj['final_own']}，差 {sj['best_own'] - sj['final_own']:+d}；" + ('差 ≥ 5，另加一行评测。' if sj['extra_row'] else '差 < 5，用最后一步，不另加行。'))
    if os.path.exists(f'{R}/checks_train.json'): c = json.load(open(f'{R}/checks_train.json')); P(f"\n核对（训练作业 {c['job']}）：投影层 {c['projector'].split('ovo_bench/')[-1]}；训练后与文件的最大差 {c['projector_maxdiff_after_training_vs_b2_file']:.6f}（冻结）；m118 快照与 ovo-126 相同 {c['m118_snapshot_equals_r126']}，m117 定义相同 {c['m117_defs_equals_r126']}。")
# ---------------- 4 smoke
P('\n## 4 冒烟核对\n')
if os.path.exists(f'{R}/smoke_checks.json'):
    s = json.load(open(f'{R}/smoke_checks.json')); P(f"- 训练冒烟（作业 {s['job']}，{s['gpu'].replace('NVIDIA ', '')}）：LoRA B = 0 接上与不接 {s['loraB0_on_vs_no_lora']['reads']} 次读最大差 {s['loraB0_on_vs_no_lora']['max_letter_diff']}；第 0 步验证 " + '；'.join(f"{r.get('set')} {r['own']} / {r['other']} / {r['none']}" for r in s['val_step0']) + '（ovo-126 第 0 步 VideoMarathon 验证 106 / 90 / 116）')
    P('- 前 5 步损失（冒烟 / 正式训练）：' + '；'.join(f"第 {r['step']} 步 ce {r['ce']} / {G.get(r['step'], {}).get('ce')}，kl {r['kl']} / {G.get(r['step'], {}).get('kl')}" for r in s['first_steps']) + (f"（正式训练 GPU {G[1]['gpu'].replace('NVIDIA ', '')}）" if 1 in G else ''))
F, FV = rdd('results/r144/smoke_f')
for v, x in FV.items(): P(f"- 评测冒烟（作业 {x['job']}，{x['gpu'].replace('NVIDIA ', '')}，视频 {v}，旧 B 重读）：" + json.dumps({k: x['checks'][k] for k in x['checks'] if 'equal' in k or 'maxdiff' in k}, ensure_ascii=False))
open(f'{R}/an144_out.md', 'w').write('\n'.join(OUT) + '\n'); print('\n'.join(OUT))

