"""ovo-126 summary (the report copies these tables). Inputs: results/r126/L/{log,val}.jsonl, checks_train.json, selected.json, eval/<s>_{lvb,val}.jsonl,
eval/<s>_cap.json (s = a: B2 projector + new LoRA; b: ovo-104 final.pt + ovo-118 arm L LoRA, re-read in the same job; a_best if present);
reference curves results/r118/L/{log,val}.jsonl; detail store = results/r123/lvb/*.jsonl key r0 (main definition: wrong in the original option
order; second: wrong after summing the four option orders' scores). Intervals: bootstrap over video clusters (LVBench 20 videos, validation 61),
seed 126, 5,000 draws."""
import json, os, glob, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r126'; L = []; P = L.append
SN = dict(a='(a) B2 投影层 + 新训的 LoRA（最后一步）', b='(b) ovo-104 投影层 + ovo-118 的 LoRA（本作业重读）', a_best='(a′) B2 投影层 + 新训的 LoRA（验证最好的一步）')
f3 = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
def jl(f):
    d = {}
    if os.path.exists(f):
        for r in map(json.loads, open(f)): d[r['step']] = r
    return [d[k] for k in sorted(d)]
def loadq(f): return {str(r['id']): r for r in map(json.loads, open(f)) if r.get('kind') == 'q'} if os.path.exists(f) else None
def meta(f): return next((r for r in map(json.loads, open(f)) if r.get('kind') == 'meta'), {})
def right(lg, gt, n_, w, avg):
    if not avg: return int(int(np.argmax(lg[f'{w}@o0'])) == gt)
    s = np.zeros(n_)
    for k in range(n_):
        sc = lg[f'{w}@o{k}']
        for p in range(n_): s[(p + k) % n_] += sc[p]
    return int(int(np.argmax(s)) == gt)
P('# ovo-126 汇总（an126.py 输出）'); P('')
# ---------------- 1 training
G = jl(f'{R}/L/log.jsonl'); V = {r['step']: r for r in jl(f'{R}/L/val.jsonl')}; G8 = jl(f'{B}/results/r118/L/log.jsonl'); V8 = {r['step']: r for r in jl(f'{B}/results/r118/L/val.jsonl')}
if G:
    P('## 1 训练过程（作业内验证：209 题、原选项顺序、逐题读）'); P('')
    P(f"新训练：{len(G)} 次更新 × 16 题；作业 {'、'.join(sorted(set(x['job'] for x in G)))}；GPU {'、'.join(sorted(set(x['gpu'].replace('NVIDIA ', '') for x in G)))}；每次更新平均 {np.mean([x['sec'] for x in G]):.2f} 秒。对照列是 ovo-118 当时（ovo-104 投影层）的训练记录。"); P('')
    P('| 更新 | 读本段的交叉熵：新 / ovo-118 | 读别的段与只给问题的 KL：新 / ovo-118 | 训练批上读本段答对率：新 / ovo-118 | 验证（读本视频证据段 / 读别的视频的段 / 只给问题）：新 | 验证：ovo-118 当时 |'); P('|---|---|---|---|---|---|')
    for s in sorted(V):
        w = [x for x in G if s - 100 < x['step'] <= s]; w8 = [x for x in G8 if s - 100 < x['step'] <= s]; v = V[s]; v8 = V8.get(s)
        P(f"| {s} | " + (f"{np.mean([x['ce'] for x in w]):.3f} / {np.mean([x['ce'] for x in w8]):.3f} | {np.mean([x['kl'] for x in w]):.4f} / {np.mean([x['kl'] for x in w8]):.4f} | {sum(x['own'] for x in w) / (16 * len(w)):.3f} / {sum(x['own'] for x in w8) / (16 * len(w8)):.3f}" if w and w8 else '– | – | –') + f" | {v['own']} / {v['other']} / {v['none']} | " + (f"{v8['own']} / {v8['other']} / {v8['none']}" if v8 else '–') + ' |')
    P('')
    if os.path.exists(f'{R}/selected.json'): sj = json.load(open(f'{R}/selected.json')); P(f"验证最好的一步：第 {sj['best_step']} 次更新（读本视频证据段答对 {sj['best_own']}），最后一步 {sj['final_own']}，差 {sj['best_own'] - sj['final_own']:+d}；" + ('差 ≥ 5，另加一行评测。' if sj['extra_row'] else '差 < 5，不另加行。')); P('')
    if os.path.exists(f'{R}/checks_train.json'): c = json.load(open(f'{R}/checks_train.json')); P(f"核对（训练作业 {c['job']}）：训练题 {c['data']['train_questions']} 道、{c['data']['train_videos']} 个视频；投影层文件 {c['projector'].split('ovo_bench/')[-1]}；它与 ovo-104 投影层参数的最大差 {c['projector_maxdiff_vs_ovo104']:.4f}（确认换了投影层）；训练后投影层与文件的最大差 {c['projector_maxdiff_after_training_vs_b2_file']:.6f}（确认冻结）。"); P('')
# ---------------- detail store
DS = {}
for f in sorted(glob.glob(f'{B}/results/r123/lvb/*.jsonl')): DS.update(loadq(f))
RES = {}; EST = {}; MASK = {}
for S, title, ck, sec in (('lvb', 'LVBench 314 题（20 个视频），只给证据段（证据片段写在最前、问题紧跟其后；逐题读）', 'video', '2'), ('val', '验证 209 题（61 个视频聚类），同样的读法', 'stem', '3')):
    Q = {s: loadq(f'{R}/eval/{s}_{S}.jsonl') for s in SN}; Q = {s: q for s, q in Q.items() if q}
    if not Q: continue
    q0 = next(iter(Q.values())); ids = sorted(q0); cls = sorted({q0[i][ck] for i in ids}); cl = np.array([cls.index(q0[i][ck]) for i in ids]); NS = len(cls); Wt = np.random.default_rng(126).multinomial(NS, [1 / NS] * NS, size=5000)
    def est(v, m=None, cl=cl, NS=NS, Wt=Wt):
        v_ = np.asarray(v, float) * (1 if m is None else m); return (v_.sum(), *np.percentile(Wt @ np.bincount(cl, weights=v_, minlength=NS), [2.5, 97.5]))
    EST[S] = est; P(f'## {sec} {title}'); P('')
    if S == 'lvb':
        wrong = np.array([1 - right(DS[i]['lg'], DS[i]['gt'], 4, 'r0', False) for i in ids], float); wrong4 = np.array([1 - right(DS[i]['lg'], DS[i]['gt'], 4, 'r0', True) for i in ids], float); MASK = dict(w=wrong, w4=wrong4)
        P(f"“细节库答错的题”：主定义 = ovo-123 细节库单独读、原选项顺序答错的 {int(wrong.sum())} 题；第二个定义 = 同一读法四种顺序分数相加后答错的 {int(wrong4.sum())} 题。只给问题的读法与权重无关，本作业只算一次。"); P('')
    for avg, nm in ((False, '原选项顺序（官方计分，主数）'), (True, '四种选项顺序分数相加')):
        X = {s: {w: np.array([right(q[i]['lg'], q[i]['gt'], q[i]['n_opt'], w, avg) for i in ids], float) for w in ('none', 'own', 'other')} for s, q in Q.items()}; RES[(S, avg)] = X
        P(f'### {nm}'); P('')
        if S == 'lvb':
            P('| 系统 | 只给问题 | 读本视频的证据段 | 读别的视频的段 | 本 − 别 [95% 区间] | 本 − 只给问题 [95% 区间] | 细节库答错的 152 题：本 / 别 | 其上 本 − 别 [95% 区间] | 细节库答错（第二个定义，131 题）：本 / 别 | 其上 本 − 别 [95% 区间] |'); P('|' + '---|' * 10)
            for s, x in X.items(): d = x['own'] - x['other']; P(f"| {SN[s]} | {int(x['none'].sum())} | {int(x['own'].sum())} | {int(x['other'].sum())} | {f3(est(d))} | {f3(est(x['own'] - x['none']))} | {int((x['own'] * wrong).sum())} / {int((x['other'] * wrong).sum())} | {f3(est(d, wrong))} | {int((x['own'] * wrong4).sum())} / {int((x['other'] * wrong4).sum())} | {f3(est(d, wrong4))} |")
            P(''); P('配对差（同一批题）：'); P(''); P('| 比较 | 读本视频 [95% 区间] | 读别的视频 | 本 − 别 | 细节库答错的 152 题上：读本视频 | 其上 本 − 别 | 第二个定义（131 题）上：本 − 别 |'); P('|' + '---|' * 7)
            for a, b in (('a', 'b'), ('a_best', 'b'), ('a_best', 'a')):
                if a in X and b in X: o = X[a]['own'] - X[b]['own']; ot = X[a]['other'] - X[b]['other']; P(f"| {a.replace('a_best', '(a′)').replace('a', '(a)') if a == 'a' else '(a′)'} − {'(b)' if b == 'b' else '(a)'} | {f3(est(o))} | {f3(est(ot))} | {f3(est(o - ot))} | {f3(est(o, wrong))} | {f3(est(o - ot, wrong))} | {f3(est(o - ot, wrong4))} |")
            P(''); bt = {}
            for s, x in X.items():
                for i, t in enumerate(ids): bt.setdefault(q0[t]['task'], {}).setdefault(s, [0, 0]); bt[q0[t]['task']][s][0] += x['own'][i]; bt[q0[t]['task']][s][1] += x['other'][i]
            P('按题型（读本视频 / 读别的视频）：' + '；'.join(f"{t}（{sum(1 for i in ids if q0[i]['task'] == t)} 题）" + ' '.join(f"{s} {int(v[0])} / {int(v[1])}" for s, v in d_.items()) for t, d_ in sorted(bt.items()))); P('')
        else:
            P('| 系统 | 只给问题 | 读本视频的证据段 | 读别的视频的段 | 本 − 别 [95% 区间] | 本 − 只给问题 [95% 区间] |'); P('|' + '---|' * 6)
            for s, x in X.items(): P(f"| {SN[s]} | {int(x['none'].sum())} | {int(x['own'].sum())} | {int(x['other'].sum())} | {f3(est(x['own'] - x['other']))} | {f3(est(x['own'] - x['none']))} |")
            if 'a' in X and 'b' in X: o = X['a']['own'] - X['b']['own']; ot = X['a']['other'] - X['b']['other']; P(''); P(f"配对差 (a) − (b)：读本视频 {f3(est(o))}；读别的视频 {f3(est(ot))}；本 − 别 {f3(est(o - ot))}")
            P('')
    P('（' + '；'.join(f"{s}：作业 {meta(f'{R}/eval/{s}_{S}.jsonl').get('job', '?')}，{meta(f'{R}/eval/{s}_{S}.jsonl').get('gpu', '?')}，LoRA 第 {meta(f'{R}/eval/{s}_{S}.jsonl').get('lora_step', '?')} 步" for s in Q) + '）'); P('')
# ---------------- 4 caption
caps = {s: json.load(open(f'{R}/eval/{s}_cap.json')) for s in SN if os.path.exists(f'{R}/eval/{s}_cap.json')}
if caps:
    P('## 4 描述对齐（ovo-104 验证 400 组的描述交叉熵，写片段时带 LoRA；越低越好）'); P(''); P('| 系统 | 写本段 | 写别的视频的段 | 本段 − 别的段 | 本段更低的组数 / 400 |'); P('|---|---|---|---|---|')
    for s, c_ in caps.items(): P(f"| {SN[s]} | {c_['ce_own']:.3f} | {c_['ce_other']:.3f} | {c_['ce_own'] - c_['ce_other']:+.3f} | {c_['own_lt_other']} |")
    P(''); P('（不带 LoRA 时：ovo-104 投影层 2.103 / 2.580 / 398，B2 投影层 2.123 / 2.471 / 400（ovo-125）；ovo-118 当时带 LoRA 是 2.123 / 2.366 / 396。）'); P('')
# ---------------- 5 checks
P('## 5 核对'); P('')
for avg, nm, old in ((True, '四种顺序相加', '64 / 122 / 81'), (False, '原选项顺序', '86 / 112 / 80')):
    X = RES.get(('lvb', avg), {})
    if 'b' in X: x = X['b']; P(f"- (b) 在本作业里重读（LVBench，{nm}；只给问题 / 本 / 别）：{int(x['none'].sum())} / {int(x['own'].sum())} / {int(x['other'].sum())}；ovo-118 当时的评测文件是 {old}。")
X = RES.get(('val', True), {})
if 'b' in X: x = X['b']; P(f"- (b) 验证（四种顺序相加）：{int(x['none'].sum())} / {int(x['own'].sum())} / {int(x['other'].sum())}；ovo-118 当时 137 / 177 / 147。")
P('')
# ---------------- 6 reading
P('## 6 事先写定的读法（E/frozen_first_tests.jsonl，sha 3cf523c9ee69）'); P('')
if ('lvb', False) in RES and 'a' in RES[('lvb', False)] and 'b' in RES[('lvb', False)]:
    dd = {}
    for avg in (False, True): X = RES[('lvb', avg)]; dd[avg] = EST['lvb']((X['a']['own'] - X['a']['other']) - (X['b']['own'] - X['b']['other']))
    same = dd[False][0] > 0 and dd[True][0] > 0; helps = dd[False][0] >= 8 and dd[False][1] > -5 and same
    P(f"- LVBench “本 − 别”的 (a) − (b)：原选项顺序 {f3(dd[False])}；四种顺序相加 {f3(dd[True])}。")
    P(f"- 门槛：原选项顺序 ≥ +8 且区间下端高于 −5，并且四种顺序相加符号相同 → {'有用' if helps else ('部分（两种计分都为正，但没到门槛）' if same else '否')}。")
P('')
open(f'{R}/an126_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
