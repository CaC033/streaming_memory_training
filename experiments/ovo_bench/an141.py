"""ovo-141 analysis -> results/r141/an141_out.md. Main metric = original option order correct (o0); 4-order mean = supplementary.
Same-job rows: gates 0.5 / 1.0 own & other (LoRA O: results/r141/lvb; LoRA N: results/r141/lvb_N). Gate 0.2 own / other, r0 (detail store alone) and masked rows from ovo-130
(results/r130/lvb, one job set, so own-other and own-r0 at gate 0.2 are same-job). Cross-job comparisons: difference and argmax agreement only.
Clustered bootstrap by video (10,000 draws, seed 0, as an140.py)."""
import json, glob, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OUT = []
P = lambda *a: OUT.append(' '.join(str(x) for x in a))
def rdd(d):
    Q = {}; V = {}
    for f in glob.glob(f'{B}/{d}/*.jsonl'):
        for l in open(f):
            x = json.loads(l)
            if x.get('kind') == 'q': Q[x['id']] = x
            elif x.get('kind') == 'video': V[x['video']] = x
    return Q, V
NO, NVO = rdd('results/r141/lvb'); NN, NVN = rdd('results/r141/lvb_N'); A0, _ = rdd('results/r130/lvb')
NEW = {'O': NO, 'N': NN}; NV = {**{('O', v): x for v, x in NVO.items()}, **{('N', v): x for v, x in NVN.items()}}
ids = sorted(A0); assert len(ids) == 314, len(ids); miss = [i for i in ids if i not in NO or i not in NN]; P(f'题数 {len(ids)}，ovo-141 缺 {len(miss)} 题'); ids = [i for i in ids if i in NO and i in NN]
vv = [A0[i]['video'] for i in ids]; am = lambda v: int(np.argmax(v)); O0, O4 = [0], [0, 1, 2, 3]
def src(g, w, s):   # (file, key)
    if g == 'r0': return A0, 'r0'
    if g == 'masked': return A0, f'masked_{w}:P:{s}'
    return (A0 if g == 0.2 else NEW[w]), f'g{g}:{w}:P:{s}'
def ok(x, k, o): v = x['lg'][f'{k}@o{o}']; return int(am(v) == (x['gt'] - o) % len(v))
def vec(sk, orders, I=None): Q, k = sk; return np.array([np.mean([ok(Q[i], k, o) for o in orders]) for i in (I or ids)])
def boot(d, v_, n=10000):
    u = sorted(set(v_)); ix = {w: [j for j, z in enumerate(v_) if z == w] for w in u}; S = np.array([d[ix[w]].sum() for w in u]); r = np.random.default_rng(0)
    b = S[r.integers(0, len(u), (n, len(u)))].sum(1); return float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
fm = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
def agree(a, b, orders): (Qa, ka), (Qb, kb) = a, b; return sum(int(am(Qa[i]['lg'][f'{ka}@o{o}']) == am(Qb[i]['lg'][f'{kb}@o{o}'])) for i in ids for o in orders)
def first(sk, orders): Q, k = sk; return sum(int(am(Q[i]['lg'][f'{k}@o{o}']) == 0) for i in ids for o in orders)
LN = {'O': '写入端 B（ovo-126 LoRA）', 'N': 'ovo-129 LoRA'}; GS = [0.2, 0.5, 1.0]; R0 = src('r0', None, None); RES = {}
P(f"只用细节库（ovo-130 文件，原顺序）答对 {vec(R0, O0).sum():.0f}，选第 1 个显示选项 {first(R0, O0)} 次；4 顺序平均 {vec(R0, O4).sum():.1f}")
for w in ('O', 'N'):
    P(f'\n## {LN[w]}：完整系统（细节库 8K + 片段区 ≤51 组，6 层，单独 softmax × 门），提示前缀状态写入，LVBench 314 题，原选项顺序\n')
    P('| 门 | 本视频片段答对 | 别的视频片段答对 | 本视频 − 别的视频（同作业）[95% 区间] | 写定读法 | 本视频 − 只用细节库 | 选第 1 个显示选项（本视频 / 别的视频，次） | 本视频与别的视频选中选项相同 |'); P('|---|---|---|---|---|---|---|---|')
    for g in GS:
        so, sx = src(g, w, 'own'), src(g, w, 'other'); d0 = vec(so, O0) - vec(sx, O0); t = boot(d0, vv); RES[(w, g)] = t
        lab = '门太小是原因之一' if (t[0] >= 6 and t[1] > 0) else ('线索' if t[0] > 3 else '不是门的问题')
        dr = vec(so, O0) - vec(R0, O0); sr = fm(boot(dr, vv)) + '（同作业）' if g == 0.2 else f'{dr.sum():+.0f}（跨作业，选中一致 {agree(so, R0, O0)}/{len(ids)}）'
        P(f"| {g}{'（ovo-130 文件）' if g == 0.2 else ''} | {vec(so, O0).sum():.0f} | {vec(sx, O0).sum():.0f} | {fm(t)} | {lab if g != 0.2 else '（参考）'} | {sr} | {first(so, O0)} / {first(sx, O0)} | {agree(so, sx, O0)}/{len(ids)} |")
    P('\n补充：每题选项循环挪 4 次取平均，用来看选项位置偏向\n'); P('| 门 | 本视频（4 顺序平均） | 别的视频（4 顺序平均） | 本视频 − 别的视频 [95% 区间] | 本视频 − 只用细节库 | 4 顺序下本视频选第 1 / 2 / 3 / 4 个显示选项（次） |'); P('|---|---|---|---|---|---|')
    for g in GS:
        so, sx = src(g, w, 'own'), src(g, w, 'other'); d4 = vec(so, O4) - vec(sx, O4); dr = vec(so, O4) - vec(R0, O4)
        c4 = collections.Counter(am(so[0][i]['lg'][f'{so[1]}@o{o}']) for i in ids for o in O4)
        P(f"| {g} | {vec(so, O4).sum():.1f} | {vec(sx, O4).sum():.1f} | {fm(boot(d4, vv))} | {fm(boot(dr, vv)) if g == 0.2 else f'{dr.sum():+.1f}（跨作业）'} | {' / '.join(str(c4[j]) for j in range(4))} |")
    P('\n跨作业：同一读法换门后与门 0.2（ovo-130）的差和选中选项相同数（原顺序）\n'); P('| 比较 | 本视频 差 / 相同 | 别的视频 差 / 相同 |'); P('|---|---|---|')
    for g in (0.5, 1.0):
        P(f"| 门 {g} − 门 0.2 | {vec(src(g, w, 'own'), O0).sum() - vec(src(0.2, w, 'own'), O0).sum():+.0f} / {agree(src(g, w, 'own'), src(0.2, w, 'own'), O0)} | {vec(src(g, w, 'other'), O0).sum() - vec(src(0.2, w, 'other'), O0).sum():+.0f} / {agree(src(g, w, 'other'), src(0.2, w, 'other'), O0)} |")
P('\n## 关键题组：只放片段（细节库遮掉）时本视频片段答对、别的视频片段答错、只用细节库答错的题（ovo-130 文件，原顺序）\n')
P('| 写入 LoRA | 题数 | 只放片段：本视频 / 别的视频 | 门 0.2：本视频 / 别的视频 | 门 0.5：本视频 / 别的视频 | 门 1.0：本视频 / 别的视频 |'); P('|---|---|---|---|---|---|')
for w in ('O', 'N'):
    mo, mx = src('masked', w, 'own'), src('masked', w, 'other')
    I = [i for i in ids if ok(mo[0][i], mo[1], 0) and not ok(mx[0][i], mx[1], 0) and not ok(A0[i], 'r0', 0)]
    cells = [f"{vec(src(g, w, 'own'), O0, I).sum():.0f} / {vec(src(g, w, 'other'), O0, I).sum():.0f}" for g in GS]
    P(f"| {LN[w]} | {len(I)} | {vec(mo, O0, I).sum():.0f} / {vec(mx, O0, I).sum():.0f} | " + ' | '.join(cells) + ' |')
P('\n## 按写定的读法（原顺序 本视频 − 别的视频，同作业）\n')
for w in ('O', 'N'):
    for g in (0.5, 1.0):
        t = RES[(w, g)]; P(f"- {LN[w]}，门 {g}：{fm(t)} → " + ('门太小是原因之一' if (t[0] >= 6 and t[1] > 0) else ('线索' if t[0] > 3 else '不是门的问题')))
P('\n## 核对\n')
bad = [v for v, x in NV.items() if any(n_ == 0 for d_ in x['checks']['section_len_per_layer'].values() for n_ in d_.values())]; P(f'- 片段区有某层长度为 0 的视频数：{len(bad)}（应为 0，6 层都放）')
P('- 各视频片段区长度示例：' + '; '.join(f"{k[0]} {k[1]} {list(x['checks']['section_len_per_layer'].values())[0]}" for k, x in sorted(NV.items())[:2]))
P('\n## 各视频的 GPU / 作业 / 用时（秒）\n'); P('; '.join(f"{k[0]}:{k[1]} {x['gpu'].replace('NVIDIA ', '')} {x['job']} {x['total']}" for k, x in sorted(NV.items())))
open(f'{B}/results/r141/an141_out.md', 'w').write('# ovo-141 分析输出（an141.py）\n' + '\n'.join(OUT) + '\n'); print('\n'.join(OUT))
