"""ovo-121 summary (the report copies these tables). Inputs: results/r121/eval/<W>_<set>_part<p>.jsonl (m121.py --mode eval; W = L (ovo-118 arm L,
recomputed in the same jobs), D, Dft), results/r121/<arm>/log.jsonl and val.jsonl, results/r121/eval/<W>_cap.json, results/r121/checks_*.json.
Counts in the original option order and order-averaged; 95% intervals: bootstrap over video clusters (LVBench 20 videos; validation 61)."""
import json, glob, os, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r121'; L = []; P = L.append
WN = dict(L='L：ovo-118 版本 L（问题紧跟片段训练的；同作业重算）', D='D：随机距离，从头训 1,000 次', Dft='Dft：从 L 接着训 500 次（随机距离）')
def load(W_, S):
    fs = sorted(glob.glob(f'{R}/eval/{W_}_{S}_part*.jsonl')); return [r for f in fs for r in map(json.loads, open(f)) if r['kind'] == 'q'] if fs else None
def right(r, w, avg):
    n = r['n_opt']
    if not avg: return int(int(np.argmax(r['lg'][f'{w}@o0'])) == r['gt'])
    s = np.zeros(n)
    for k in range(n):
        sc = r['lg'][f'{w}@o{k}']
        for p in range(n): s[(p + k) % n] += sc[p]
    return int(int(np.argmax(s)) == r['gt'])
f3 = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
P('# ovo-121 汇总（an121.py 输出）'); P(''); P('## 1 训练过程（作业内验证：209 题、原选项顺序、逐题读）'); P('')
for arm in ('D', 'Dft'):
    f = f'{R}/{arm}/log.jsonl'
    if not os.path.exists(f): continue
    G = {}
    for r in map(json.loads, open(f)): G[r['step']] = r
    G = [G[k] for k in sorted(G)]; V = {}
    for r in map(json.loads, open(f'{R}/{arm}/val.jsonl')): V[r['step']] = r
    P(f"### 版本 {arm}：{len(G)} 次更新 × 16 题；GPU {sorted(set(r['gpu'].replace('NVIDIA ', '') for r in G))}；作业 {sorted(set(r['job'] for r in G))}；每次更新平均 {np.mean([r['sec'] for r in G]):.2f} 秒；间隔平均 {np.mean([r['mean_gap'] for r in G]):.1f} 个槽位，间隔为 0 的样本占 {sum(r['n_gap0'] for r in G) / (len(G) * 16):.3f}"); P('')
    P('| 更新 | 读本段的交叉熵 | 读别的视频的段时与只给问题的 KL | 训练题答对率：读本段 / 读别的段 / 只给问题 | 验证：读本段（问题紧跟）/ 读本段（隔 100 个空槽位）/ 读别的视频的段 / 只给问题 |'); P('|---|---|---|---|---|')
    if 0 in V: P(f"| 0 | – | – | – | {V[0]['own']} / {V[0]['own_far']} / {V[0]['other']} / {V[0]['none']} |")
    for a in range(0, len(G), 100):
        w = G[a:a + 100]; s = w[-1]['step']; v = V.get(s)
        P(f"| {w[0]['step']}–{s} | {np.mean([x['ce'] for x in w]):.3f} | {np.mean([x['kl'] for x in w]):.4f} | {sum(x['own'] for x in w) / (len(w) * 16):.3f} / {sum(x['other'] for x in w) / (len(w) * 16):.3f} / {sum(x['none'] for x in w) / (len(w) * 16):.3f} | " + (f"{v['own']} / {v['own_far']} / {v['other']} / {v['none']} |" if v else '– |'))
    P('')
RES = {}
for S, title, ck in (('lvb', 'LVBench 314 题（20 个视频）', 'video'), ('val', '验证 209 题（61 个视频聚类）', 'stem')):
    D0 = {W_: load(W_, S) for W_ in WN}
    if not any(D0.values()): continue
    P(f"## {'2' if S == 'lvb' else '3'} {title}"); P('')
    for avg in (True, False):
        P(f"### {'4 种选项顺序平均后' if avg else '原选项顺序'}"); P('')
        P('| 权重 | 只给问题 | a 证据不合并写在最前，问题紧跟 | 别的视频的证据段写在最前 | b 证据不合并留在原槽位，问题排在最后 | ' + ('d 合并的证据组留在原位 | ' if S == 'lvb' else '') + '全部片段：本视频 | 全部片段：另一个视频 | 全部片段：证据组被换 | a − b [95% 区间] | ' + ('a − d [95% 区间] | ' if S == 'lvb' else '') + 'a − 别的视频的证据段 [95% 区间] | 全部片段：本 − 另一个 [95% 区间] | 全部片段：本 − 证据组被换 [95% 区间] |')
        P('|' + '---|' * (14 if S == 'lvb' else 12)); C = {}
        for W_, Q in D0.items():
            if not Q: continue
            Q = sorted(Q, key=lambda r: str(r['id'])); cls = sorted({r[ck] for r in Q}); cl = np.array([cls.index(r[ck]) for r in Q]); NS = len(cls); Wt = np.random.default_rng(121).multinomial(NS, [1 / NS] * NS, size=5000)
            est = lambda v, cl=cl, NS=NS, Wt=Wt: (lambda v_: (v_.sum(), *np.percentile(Wt @ np.bincount(cl, weights=v_, minlength=NS), [2.5, 97.5])))(np.asarray(v, float))
            c = {w: np.array([right(r, w, avg) for r in Q]) for w in ('none', 'a', 'aoth', 'b', 'own', 'other', 'swap') + (('d',) if S == 'lvb' else ())}; C[W_] = (c, est, Q); RES[(W_, S, avg)] = dict(a=int(c['a'].sum()), b=int(c['b'].sum()), ab=est(c['a'] - c['b']), own=int(c['own'].sum()), other=int(c['other'].sum()), oo=est(c['own'] - c['other']))
            P(f"| {WN[W_]} | {c['none'].sum()} | {c['a'].sum()} | {c['aoth'].sum()} | {c['b'].sum()} | " + (f"{c['d'].sum()} | " if S == 'lvb' else '') + f"{c['own'].sum()} | {c['other'].sum()} | {c['swap'].sum()} | {f3(est(c['a'] - c['b']))} | " + (f"{f3(est(c['a'] - c['d']))} | " if S == 'lvb' else '') + f"{f3(est(c['a'] - c['aoth']))} | {f3(est(c['own'] - c['other']))} | {f3(est(c['own'] - c['swap']))} |")
        P('')
        if 'L' in C:
            P('相对 L 的变化（同一作业、同一批题配对）：'); P(''); P('| 权重 | a [95% 区间] | b [95% 区间] | ' + ('d [95% 区间] | ' if S == 'lvb' else '') + '全部片段：本视频 [95% 区间] | 全部片段：另一个视频 [95% 区间] | 别的视频的证据段 [95% 区间] |'); P('|' + '---|' * (7 if S == 'lvb' else 6))
            c0, est, Q0 = C['L']
            for W_ in ('D', 'Dft'):
                if W_ not in C: continue
                c1 = C[W_][0]; assert [r['id'] for r in C[W_][2]] == [r['id'] for r in Q0]
                P(f"| {W_} − L | {f3(est(c1['a'] - c0['a']))} | {f3(est(c1['b'] - c0['b']))} | " + (f"{f3(est(c1['d'] - c0['d']))} | " if S == 'lvb' else '') + f"{f3(est(c1['own'] - c0['own']))} | {f3(est(c1['other'] - c0['other']))} | {f3(est(c1['aoth'] - c0['aoth']))} |")
            P('')
        if avg and S == 'lvb':
            tk = lambda r: r['task'] if isinstance(r['task'], str) else ','.join(r['task']); Qa = next(v for v in D0.values() if v); tasks = sorted({tk(r) for r in Qa}); P('按题型（答对数：只给问题 / a / b / d / 全部片段本视频）：'); P(''); P('| 权重 | ' + ' | '.join(f"{t}（{sum(1 for r in Qa if tk(r) == t)} 题）" for t in tasks) + ' |'); P('|---|' + '---|' * len(tasks))
            for W_, Q in D0.items():
                if Q: P(f'| {W_} | ' + ' | '.join(' / '.join(str(sum(right(r, w, True) for r in Q if tk(r) == t)) for w in ('none', 'a', 'b', 'd', 'own')) for t in tasks) + ' |')
            P(''); P('按“最后一个证据片段离问题有多远”分（b 读法；槽位数 = 片段总数 − 最后一个证据片段的序号 − 1；答对数 a / b）：'); P(''); P('| 权重 | 0–9 个槽位 | 10–39 | 40–79 | 80 以上 |'); P('|---|---|---|---|---|')
            for W_, Q in D0.items():
                if Q:
                    gp = lambda r: r['T'] - r['last_seg'] - 1; bins = ((0, 9), (10, 39), (40, 79), (80, 10 ** 6)); P(f'| {W_} | ' + ' | '.join(f"{sum(right(r, 'a', True) for r in Q if lo <= gp(r) <= hi)} / {sum(right(r, 'b', True) for r in Q if lo <= gp(r) <= hi)}（{sum(1 for r in Q if lo <= gp(r) <= hi)} 题）" for lo, hi in bins) + ' |')
            P('')
    Qa = next(v for v in D0.values() if v); P(f"（{len(Qa)} 题，{len({r[ck] for r in Qa})} 个视频聚类；各权重的行都在同一批作业里算：{sorted({json.loads(open(f).readlines()[-1])['job'] for f in glob.glob(f'{R}/eval/*_{S}_part*.jsonl')})}）"); P('')
P('## 4 描述对齐（ovo-104 验证 400 组，描述的交叉熵，越低越好）'); P(''); P('| 权重 | 写本段 | 写别的视频的段 | 本段更低的组数 / 400 |'); P('|---|---|---|---|')
for W_ in WN:
    f = f'{R}/eval/{W_}_cap.json'
    if os.path.exists(f): c = json.load(open(f)); P(f"| {WN[W_]} | {c['ce_own']:.3f} | {c['ce_other']:.3f} | {c['own_lt_other']} |")
P(''); P('（ovo-118 报告里：起点 2.104 / 2.580 / 398，版本 L 2.123 / 2.366 / 396。这里写片段的位置是问题紧跟其后。）'); P('')
P('## 5 核对项'); P('')
for f in sorted(glob.glob(f'{R}/checks_*.json')):
    c = json.load(open(f)); nm = os.path.basename(f)
    if 'gap0_B0_vs_ovo118_forward_maxdiff_nograd' in c: P(f"- {nm}（作业 {c['job']}）：间隔 0、起始槽位 0、B = 0 时，训练前向与 ovo-118 的训练前向在一批 {c['rows']} 题上的字母分数最大差：不带梯度 {c['gap0_B0_vs_ovo118_forward_maxdiff_nograd']}，带梯度 {c['gap0_B0_vs_ovo118_forward_maxdiff_grad']}；第 0 步验证 {c['val_step0']['own']} / {c['val_step0']['own_far']} / {c['val_step0']['other']} / {c['val_step0']['none']}（题数 {c['val_step0']['n']}）。")
    if 'ovo118_L_monitor_step1000' in c: o = c['ovo118_L_monitor_step1000']; v = c['val_step0']; P(f"- {nm}（作业 {c['job']}）：Dft 第 0 步的验证（读本段 / 读别的视频的段 / 只给问题）{v['own']} / {v['other']} / {v['none']}；ovo-118 版本 L 最后一步在它自己作业里是 {o['own']} / {o['other']} / {o['none']}。隔 100 个空槽位读本段 {v['own_far']}。")
P('')
P('## 6 事先写定的读法（E/frozen_first_tests.jsonl，sha ed3e176150af）'); P('')
cand = [(RES[(a, 'lvb', True)]['ab'][0], a) for a in ('D', 'Dft') if (a, 'lvb', True) in RES]
for W_ in WN:
    x = RES.get((W_, 'lvb', True))
    if x: P(f"- {W_}，LVBench 换序平均：a {x['a']}，b {x['b']}，a − b = {f3(x['ab'])}；全部片段在场：本视频 {x['own']}，另一个视频 {x['other']}，差 {f3(x['oo'])}")
if cand:
    best = min(cand)[1]; x = RES[(best, 'lvb', True)]; v = '距离的代价去掉了' if (x['ab'][0] <= 4 and x['a'] >= 116) else ('没去掉（a − b ≥ +9）' if x['ab'][0] >= 9 else '部分')
    P(''); P(f"- 主指标（D 与 Dft 中 a − b 较小的一个 = {best}）：a = {x['a']}，a − b = {f3(x['ab'])} → {v}")
P(''); open(f'{R}/an121_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
