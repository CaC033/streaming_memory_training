"""ovo-119 summary tables (the report copies these). Inputs: results/r119/eval/<arm>_{lvb,val}.jsonl (m119.py --mode eval), results/r119/<arm>/log.jsonl
and val.jsonl, results/r119/smoke_checks.json. Reads: none = question only (position QMP+1); nsh = question only at the position after all
segment slots; own = all groups; other = other stream's / video's groups; swap = own with the evidence group(s) replaced by the other's groups
at the same slots; ev = evidence segment(s) only (the ovo-118 read); LVBench ownU / otherU / swapU = unmerged. Counts in the original option
order (k = 0) and order-averaged (each original option's score averaged over the cyclic orders). 95% intervals: bootstrap over video clusters
(validation: the question's video 'stem', LVBench: the 20 videos), 5,000 multinomial draws (as an116 / an118)."""
import json, glob, os, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r119'; OUT = f'{R}/an119_out.md'; L = []; P = L.append
ARMS = [('N0', '不训练（片段条目放在普通的同一个 softmax 里）'), ('G', '只训 48 个门（最后一步）'), ('GQ', '门 + 路 2 查询 LoRA（最后一步）'),
        ('GQS', '后加：GQ + 一半的反例是“本流、但证据段换成另一条流的”'), ('GQA', '后加：GQ + 证据段注意力项'), ('GQSA', '后加：GQ + 两项都加')]
def load(tag, S):
    f = f'{R}/eval/{tag}_{S}.jsonl'
    if not os.path.exists(f): return None, None
    rows = [json.loads(l) for l in open(f)]; return [r for r in rows if r['kind'] == 'q'], [r for r in rows if r['kind'] == 'meta'][0]
def right(r, w, avg):
    n = r['n_opt']
    if not avg: return int(int(np.argmax(r['lg'][f'{w}@o0'])) == r['gt'])
    s = np.zeros(n)
    for k in range(n):
        sc = r['lg'][f'{w}@o{k}']
        for p in range(n): s[(p + k) % n] += sc[p]
    return int(int(np.argmax(s)) == r['gt'])
def boot(Q, ck):
    cls = sorted({r[ck] for r in Q}); cl = np.array([cls.index(r[ck]) for r in Q]); NS = len(cls); W = np.random.default_rng(119).multinomial(NS, [1 / NS] * NS, size=5000)
    def est(v): v = np.asarray(v, float); b = W @ np.bincount(cl, weights=v, minlength=NS); lo, hi = np.percentile(b, [2.5, 97.5]); return v.sum(), lo, hi
    def ratio(a, b_):
        a = np.asarray(a, float); b_ = np.asarray(b_, float); na = W @ np.bincount(cl, weights=a, minlength=NS); nb = W @ np.bincount(cl, weights=b_, minlength=NS); ok = nb > 0
        if b_.sum() <= 0 or ok.sum() < 100: return None
        lo, hi = np.percentile(na[ok] / nb[ok], [2.5, 97.5]); return a.sum() / b_.sum(), lo, hi, int((~ok).sum())
    return est, ratio, NS
f3 = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
fr = lambda t: '无定义（只给证据组没有超过只给问题）' if t is None else f'{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]' + (f'（{t[3]} 次抽样分母 ≤ 0，未计入）' if t[3] else '')
P('# ovo-119 汇总（an119.py 输出）'); P(''); RES = {}
# ---------------- training
P('## 1 训练过程（训练作业内的验证：209 题、原选项顺序、逐题读）'); P('')
for arm, lab in ARMS[1:]:
    f = f'{R}/{arm}/log.jsonl'
    if not os.path.exists(f): continue
    G = {}
    for r in map(json.loads, open(f)): G[r['step']] = r
    G = [G[s] for s in sorted(G)]; V = {}
    for r in map(json.loads, open(f'{R}/{arm}/val.jsonl')): V[r['step']] = r
    P(f"### 版本 {arm}（{lab}）：{len(G)} 次更新 × 16 题；GPU {sorted(set(r['gpu'].replace('NVIDIA ', '') for r in G))}；作业 {sorted(set(r['job'] for r in G))}；每次更新平均 {np.mean([r['sec'] for r in G]):.2f} 秒"); P('')
    P('| 更新 | 读本流全部段的交叉熵 | 读另一条流时与只给问题的 KL | 训练题答对率：读本流 / 读另一条流 / 只给问题 | 门的平均绝对值 | 查询 LoRA 的 B 最大绝对值 | 验证 209：读本流 / 读另一条流 / 只给问题 | 证据段注意力份额 ÷ 均匀：训练批 / 验证 |'); P('|---|---|---|---|---|---|---|---|')
    sh = lambda v: (f"{v['att_share']:.2f}" if v and v.get('att_share') is not None else '–')
    if 0 in V: P(f"| 0 | – | – | – | 0 | 0 | {V[0]['own']} / {V[0]['other']} / {V[0]['none']} | – / {sh(V[0])} |")
    for a in range(0, len(G), 100):
        w = G[a:a + 100]; s = w[-1]['step']; v = V.get(s)
        P(f"| {w[0]['step']}–{s} | {np.mean([x['ce'] for x in w]):.3f} | {np.mean([x['kl'] for x in w]):.4f} | {sum(x['own'] for x in w) / (len(w) * 16):.3f} / {sum(x['other'] for x in w) / (len(w) * 16):.3f} / {sum(x['none'] for x in w) / (len(w) * 16):.3f} | {w[-1]['gate_absmean']:.4f} | {w[-1]['qB_absmax']:.5f} | "
          + (f"{v['own']} / {v['other']} / {v['none']} |" if v else '– |') + (f" {np.mean([x['att_share'] for x in w if x.get('att_share') is not None]):.2f} / {sh(v)} |" if any(x.get('att_share') is not None for x in w) else ' – / – |'))
    P('')
# ---------------- main tables
for S, title, ck in (('lvb', 'LVBench 314 题（20 个视频，从不参与训练；合并到 ≤ 51 组）', 'video'), ('val', '验证 209 题（20 条验证流，21–51 段不合并）', 'stem')):
    P(f"## {'2' if S == 'lvb' else '3'} {title}"); P('')
    for avg in (True, False):
        P(f"### {'4 种选项顺序平均后' if avg else '原选项顺序'}"); P('')
        P('| 版本 | 1 只给问题 | 只给问题（排在所有段之后的位置） | 2 本视频全部组 | 3 另一个视频的组 | 4 证据组换成另一个视频的 | 5 只给证据组 | 2 − 3 [95% 区间] | 2 − 4 [95% 区间] | 2 − 1 [95% 区间] | 5 − 1 [95% 区间] | (2 − 1) / (5 − 1) [95% 区间]（分母是本版本自己的“只给证据组”提升） | (2 − 1) ÷ N0 的 (5 − 1) [95% 区间]（各版本同一个分母） |'); P('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        Q0n, _m0 = load('N0', S); e0 = {r['id']: right(r, 'ev', avg) - right(r, 'none', avg) for r in (Q0n or [])}
        for arm, lab in ARMS:
            Q, meta = load(arm, S)
            if not Q: continue
            est, ratio, NS = boot(Q, ck); c = {w: np.array([right(r, w, avg) for r in Q]) for w in ('none', 'nsh', 'own', 'other', 'swap', 'ev')}
            RES[(arm, S, avg)] = dict(n=len(Q), clusters=NS, **{w: int(v.sum()) for w, v in c.items()}, d23=est(c['own'] - c['other']), d24=est(c['own'] - c['swap']), d21=est(c['own'] - c['none']), d51=est(c['ev'] - c['none']), ratio=ratio(c['own'] - c['none'], c['ev'] - c['none']))
            x = RES[(arm, S, avg)]; P(f"| {arm}：{lab} | {x['none']} | {x['nsh']} | {x['own']} | {x['other']} | {x['swap']} | {x['ev']} | {f3(x['d23'])} | {f3(x['d24'])} | {f3(x['d21'])} | {f3(x['d51'])} | {fr(x['ratio'])} | {fr(ratio(c['own'] - c['none'], np.array([e0[r['id']] for r in Q])) if e0 else None)} |")
        Q, meta = load('N0', S)
        if Q: P(''); P(f"（{len(Q)} 题，{len({r[ck] for r in Q})} 个视频聚类；每题在场的段数 {min(r['T'] for r in Q)}–{max(r['T'] for r in Q)}，组数 {min(r['n_groups'] for r in Q)}–{max(r['n_groups'] for r in Q)}；证据所在的组数分布 {dict(sorted(collections.Counter(len(r['ev_groups']) for r in Q).items()))}）")
        P('')
    if S == 'lvb':
        P('### LVBench 不合并（全部 30 秒片段各占一个槽位），4 种选项顺序平均'); P(''); P('| 版本 | 本视频全部段 | 另一个视频的段 | 证据段换成另一个视频的 | 本视频 − 另一个视频 [95% 区间] | 本视频 − 证据段被换 [95% 区间] | 本视频 − 只给问题 [95% 区间] |'); P('|---|---|---|---|---|---|---|')
        for arm, lab in ARMS:
            Q, meta = load(arm, S)
            if not Q: continue
            est, ratio, NS = boot(Q, ck); c = {w: np.array([right(r, w, True) for r in Q]) for w in ('none', 'ownU', 'otherU', 'swapU')}
            P(f"| {arm} | {c['ownU'].sum()} | {c['otherU'].sum()} | {c['swapU'].sum()} | {f3(est(c['ownU'] - c['otherU']))} | {f3(est(c['ownU'] - c['swapU']))} | {f3(est(c['ownU'] - c['none']))} |")
        P(''); P('### LVBench 按题型（合并 51 组，4 种顺序平均；答对数：只给问题 / 本视频全部组 / 另一个视频的组 / 证据组被换 / 只给证据组）'); P('')
        Q0, _ = load('N0', S); tk = lambda r: r['task'] if isinstance(r['task'], str) else ','.join(r['task']); tasks = sorted({tk(r) for r in (Q0 or [])}); P('| 版本 | ' + ' | '.join(tasks) + ' |'); P('|---|' + '---|' * len(tasks))
        if Q0: P('| 题数 | ' + ' | '.join(str(sum(1 for r in Q0 if tk(r) == t)) for t in tasks) + ' |')
        for arm, lab in ARMS:
            Q, meta = load(arm, S)
            if Q: P(f'| {arm} | ' + ' | '.join(' / '.join(str(sum(right(r, w, True) for r in Q if tk(r) == t)) for w in ('none', 'own', 'other', 'swap', 'ev')) for t in tasks) + ' |')
        P('')
# ---------------- attention on the evidence group(s)
P('## 4 注意力有没有落在证据所在的组上（原选项顺序、读本视频全部组、给出字母分数的那个 token）'); P('')
P('（数值 = 证据组拿到的注意力份额 ÷ 均匀分配时的份额，1 = 和均匀一样；G / GQ 是路 2 的注意力，N0 是落在片段条目上的那部分注意力；每层 8 个查询头取平均；“答对 / 答错”按该题读本视频全部组、原顺序是否答对分。）'); P('')
P('| 版本 / 题集 | 题数 答对 / 答错 | ' + ' | '.join(f'第 {li} 层 答对 / 答错' for li in (3, 7, 11, 15, 19, 23)) + ' | N0：片段条目拿到的总注意力（6 层平均） |'); P('|---|---|' + '---|' * 7)
for arm, lab in ARMS:
    for S in ('lvb', 'val'):
        Q, meta = load(arm, S)
        if not Q or not Q[0].get('att'): continue
        ok = np.array([right(r, 'own', False) for r in Q]).astype(bool); A_ = np.array([np.mean(r['att']['ratio'], 1) for r in Q]); sm = np.mean([np.mean(r['att']['secmass']) for r in Q])
        P(f"| {arm} / {'LVBench' if S == 'lvb' else '验证'} | {int(ok.sum())} / {int((~ok).sum())} | " + ' | '.join(f'{A_[ok, j].mean():.2f} / {A_[~ok, j].mean():.2f}' for j in range(6)) + f" | {sm:.4f} |" if arm == 'N0' else
          f"| {arm} / {'LVBench' if S == 'lvb' else '验证'} | {int(ok.sum())} / {int((~ok).sum())} | " + ' | '.join(f'{A_[ok, j].mean():.2f} / {A_[~ok, j].mean():.2f}' for j in range(6)) + ' | – |')
P('')
for arm, lab in ARMS[1:]:
    Q, meta = load(arm, 'lvb')
    if not meta: continue
    P(f"### 版本 {arm} 训练后的门（6 层 × 8 个查询头；查询 LoRA 的 B 最大绝对值 {meta['qB_absmax']:.5f}）"); P(''); P('| 层 | ' + ' | '.join(f'头 {h}' for h in range(8)) + ' |'); P('|---|' + '---|' * 8)
    for j, li in enumerate((3, 7, 11, 15, 19, 23)): P(f'| {li} | ' + ' | '.join(f'{v:+.3f}' for v in meta['gate'][j]) + ' |')
    P('')
# ---------------- N0 evidence-only vs ovo-118 arm L
Q, meta = load('N0', 'lvb'); f118 = f'{B}/results/r118/eval/L_final_lvb.jsonl'
if Q and os.path.exists(f118):
    R8 = {r['id']: r for r in map(json.loads, open(f118)) if r['kind'] == 'q'}; mx = max(max(abs(a - b) for a, b in zip(r['lg'][f'ev@o{k}'], R8[r['id']]['lg'][f'own@o{k}'])) for r in Q for k in range(r['n_opt']))
    P('## 5 与 ovo-118 版本 L 的衔接（LVBench，4 种顺序平均）'); P('')
    P(f"- 本实验 N0 的“只给证据组” {sum(right(r, 'ev', True) for r in Q)}、只给问题 {sum(right(r, 'none', True) for r in Q)}；ovo-118 版本 L 最后一步（作业 35083190）读本段 {sum(right(R8[r['id']], 'own', True) for r in Q)}、只给问题 {sum(right(R8[r['id']], 'none', True) for r in Q)}；两次作业逐读字母分数最大差 {mx:.3f}，“只给证据组”对错不同的题 {sum(int(right(r, 'ev', True) != right(R8[r['id']], 'own', True)) for r in Q)} 道。（ovo-118 的“读别的视频的段”81 不在本实验的五种读法里，没有重算。）"); P('')
# ---------------- checks
if os.path.exists(f'{R}/smoke_checks.json'):
    s = json.load(open(f'{R}/smoke_checks.json')); P('## 6 核对项（冒烟作业 ' + str(s['job']) + '）'); P('')
    e = s['ev_only_vs_ovo118_L_final']; P(f"- 只给证据组的读法对 ovo-118 版本 L 的逐读结果：{e['reads']} 次读，最大差 {e['max_diff']}，选项不同 {e['choice_differs']}。")
    P(f"- 缓存的片段键值（逐段写）与当场重新写的最大绝对差 {s['cache_vs_fresh_single_maxabs']}；训练用的成批写出的键值与逐段写的相对差平均 {s['batched_vs_single_rel']:.4f}。")
    P(f"- 门全为 0 时，带门读法与“只给问题（同一位置）”逐读完全相同：{s['gates0_equals_question_only_shifted']}。")
    P(f"- 本实验的带门读法与 m111g 的带门读法（随机门值）字母分数最大差 {s['attn119_vs_m111g_random_gates_maxdiff']}；查询 LoRA 的 B=0 时 GQ 与 G 最大差 {s['GQ_B0_vs_G_maxdiff']}，B≠0 时 {s['GQ_Bnonzero_vs_G_maxdiff']:.3f}。")
    b = s['batched_vs_single_gated_read']; P(f"- 训练用的成批带门读法与逐题读（随机门值，{b['rows']} 行）：读本流最大差 {b['max_diff_own']:.3f}，只给问题最大差 {b['max_diff_qonly']:.3f}，选项不同 {b['choice_differs']}。")
    g = s['lvb_groups']; P(f"- LVBench 20 个视频的片段数 {min(x['T'] for x in g)}–{max(x['T'] for x in g)}，合并后组数 {min(x['groups'] for x in g)}–{max(x['groups'] for x in g)}，一组最多含 {max(x['max_group'] for x in g)} 段。"); P('')
# ---------------- did the attention term fit the training set? (added arms) and the probe
P('## 8 注意力项在训练集上拟合了没有（查询 LoRA 学习率 1e-4，rank 16）'); P('')
P('| 版本 | 注意力项（−log 证据段注意力，层和头平均）：第 1–100 / 401–500 / 901–1000 次更新 | 训练批上证据段注意力份额 ÷ 均匀：第 1–100 / 401–500 / 901–1000 次 | 验证上的份额：第 0 步 / 第 1000 步 | 查询 LoRA 的 B：Frobenius 范数（6 层合计）/ 最大绝对值 | 门的平均绝对值 |'); P('|---|---|---|---|---|---|')
try:
    import torch
    for arm in ('GQ', 'GQS', 'GQA', 'GQSA'):
        f = f'{R}/{arm}/log.jsonl'
        if not os.path.exists(f) or not os.path.exists(f'{R}/{arm}/final.pt'): continue
        G = {}
        for r in map(json.loads, open(f)): G[r['step']] = r
        G = [G[k] for k in sorted(G)]; V = {}
        for r in map(json.loads, open(f'{R}/{arm}/val.jsonl')): V[r['step']] = r
        st = torch.load(f'{R}/{arm}/final.pt', map_location='cpu', weights_only=False); bn = float(sum(float(v.float().pow(2).sum()) for v in st['qB'].values()) ** 0.5); bm = max(float(v.abs().max()) for v in st['qB'].values())
        seg = lambda k, a, b: (f"{np.mean([x[k] for x in G[a:b] if x.get(k) is not None]):.3f}" if any(x.get(k) is not None for x in G[a:b]) else '–')
        vs = lambda t: (f"{V[t]['att_share']:.2f}" if t in V and V[t].get('att_share') is not None else '–')
        P(f"| {arm} | {seg('att', 0, 100)} / {seg('att', 400, 500)} / {seg('att', 900, 1000)} | {seg('att_share', 0, 100)} / {seg('att_share', 400, 500)} / {seg('att_share', 900, 1000)} | {vs(0)} / {vs(1000)} | {bn:.3f} / {bm:.4f} | {float(st['gate'].abs().mean()):.3f} |")
except Exception as e: P(f'（未算：{type(e).__name__}: {e}）')
P(''); P('（GQ 的训练日志没有记注意力份额；它的评测注意力见第 4 节。）'); P('')
if os.path.exists(f'{R}/probe_out.md'):
    P('## 9 探针：只凭写好不动的键，能不能把证据所在的组挑出来（m119p.py 输出）'); P(''); P(open(f'{R}/probe_out.md').read()); P('')
# ---------------- pre-stated reading
P('## 7 事先写定的读法（E/frozen_first_tests.jsonl，sha 092fb12bcfea）'); P('')
cand = [(RES[(a, 'lvb', True)]['d23'][0], a) for a in ('G', 'GQ') if (a, 'lvb', True) in RES]
for arm, lab in ARMS:
    for S, nmS in (('lvb', 'LVBench 合并 51 组'), ('val', '验证 209')):
        x = RES.get((arm, S, True))
        if x: P(f"- {arm}，{nmS}：读法2 − 读法3 = {f3(x['d23'])}；读法2 − 读法4 = {f3(x['d24'])}；读法2 − 读法1 = {f3(x['d21'])}；保住的证据组提升 (2 − 1)/(5 − 1) = {fr(x['ratio'])}")
if cand:
    best = max(cand)[1]; x = RES[(best, 'lvb', True)]; d = x['d23']; v = '通过' if (d[0] >= 20 and d[1] > 0 and x['d24'][0] > 0) else ('没学会挑（读法2 − 读法3 < +8）' if d[0] < 8 else '部分')
    P(''); P(f"- 主指标（G 与 GQ 中 LVBench 读法2 − 读法3 较大的一个 = {best}）：{f3(d)}，读法2 − 读法4 = {f3(x['d24'])} → {v}")
for a in ('GQS', 'GQA', 'GQSA'):
    x = RES.get((a, 'lvb', True))
    if x:
        d = x['d23']; v = '通过' if (d[0] >= 20 and d[1] > 0 and x['d24'][0] > 0) else ('没学会挑（读法2 − 读法3 < +8）' if d[0] < 8 else '部分')
        P(f"- 冻结读法之后加的版本 {a}（同一条规则，不改）：读法2 − 读法3 = {f3(d)}，读法2 − 读法4 = {f3(x['d24'])} → {v}")
P(''); open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
