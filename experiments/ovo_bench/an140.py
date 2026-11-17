"""ovo-140 analysis -> results/r140/an140_out.md. Main metric = original option order correct (o0); 4-order mean = supplementary.
Same-job rows (r0, own3, other3) from results/r140/lvb; 6-layer own from ovo-136 (results/r136/lvb 'own'), 6-layer other from ovo-130
(results/r130/lvb 'g0.2:O:P:other'; ovo-136 took other from these files). Cross-job comparisons: difference and argmax agreement only.
Clustered bootstrap by video (10,000 draws, seed 0, as an136.py)."""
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
N, NV = rdd('results/r140/lvb'); A6, _ = rdd('results/r136/lvb'); A0, _ = rdd('results/r130/lvb')
ids = sorted(A0); assert len(ids) == 314, len(ids); miss = [i for i in ids if i not in N]; P(f'题数 {len(ids)}，ovo-140 缺 {len(miss)} 题'); ids = [i for i in ids if i in N]
vv = [N[i]['video'] for i in ids]; am = lambda v: int(np.argmax(v))
SRC = {'只用细节库 r0（本作业）': (N, 'r0'), '本视频片段，只放 3 层 own3': (N, 'own3'), '别的视频片段，只放 3 层 other3': (N, 'other3'),
       '本视频片段，6 层都放 own6（ovo-136）': (A6, 'own'), '别的视频片段，6 层都放 other6（ovo-130）': (A0, 'g0.2:O:P:other')}
def ok(x, k, o): v = x['lg'][f'{k}@o{o}']; return int(am(v) == (x['gt'] - o) % len(v))
def vec(nm, orders, I=None): Q, k = SRC[nm]; return np.array([np.mean([ok(Q[i], k, o) for o in orders]) for i in (I or ids)])
def boot(d, v_, n=10000):
    u = sorted(set(v_)); ix = {w: [j for j, z in enumerate(v_) if z == w] for w in u}; S = np.array([d[ix[w]].sum() for w in u]); r = np.random.default_rng(0)
    b = S[r.integers(0, len(u), (n, len(u)))].sum(1); return float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
fm = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
O0, O4 = [0], [0, 1, 2, 3]
P('\n## 主表：LVBench 314 题，原选项顺序（写入端 B，细节库 8K + 片段区 ≤51 组，单独 softmax × 门 0.2，提示前缀状态写入）\n')
P('| 读法 | 原顺序答对 | 原顺序选第 1 个显示选项（次） | 4 顺序平均答对（补充：每题选项循环挪 4 次取平均，用来看选项位置偏向） | 4 顺序下选第 1 / 2 / 3 / 4 个显示选项（次） |'); P('|---|---|---|---|---|')
for nm, (Q, k) in SRC.items():
    c0 = collections.Counter(am(Q[i]['lg'][f'{k}@o0']) for i in ids); c4 = collections.Counter(am(Q[i]['lg'][f'{k}@o{o}']) for i in ids for o in O4)
    P(f"| {nm} | {vec(nm, O0).sum():.0f} | {c0[0]} | {vec(nm, O4).sum():.1f} | {' / '.join(str(c4[j]) for j in range(4))} |")
c0 = collections.Counter(N[i]['gt'] for i in ids); P(f'| （正确答案在第 1 个位置的题数，原顺序） | {c0[0]} | | | |')
P('\n## 差值（同作业的配对差带按视频自助 95% 区间；跨作业的只报差值和选中选项一致数）\n')
P('| 比较 | 原顺序差 [95% 区间] | 4 顺序平均差（补充）[95% 区间] | 选中选项相同（原顺序 / 4 顺序） |'); P('|---|---|---|---|')
def agree(a, b, orders): (Qa, ka), (Qb, kb) = SRC[a], SRC[b]; return sum(int(am(Qa[i]['lg'][f'{ka}@o{o}']) == am(Qb[i]['lg'][f'{kb}@o{o}'])) for i in ids for o in orders)
RES = {}
for lab, a, b, same in (('own3 − other3（同作业，主读数）', '本视频片段，只放 3 层 own3', '别的视频片段，只放 3 层 other3', True),
                        ('own3 − r0（同作业）', '本视频片段，只放 3 层 own3', '只用细节库 r0（本作业）', True),
                        ('other3 − r0（同作业）', '别的视频片段，只放 3 层 other3', '只用细节库 r0（本作业）', True),
                        ('own3 − own6（跨作业，ovo-136）', '本视频片段，只放 3 层 own3', '本视频片段，6 层都放 own6（ovo-136）', False),
                        ('other3 − other6（跨作业，ovo-130）', '别的视频片段，只放 3 层 other3', '别的视频片段，6 层都放 other6（ovo-130）', False),
                        ('own6 − other6（参考，ovo-136 对 ovo-130）', '本视频片段，6 层都放 own6（ovo-136）', '别的视频片段，6 层都放 other6（ovo-130）', False)):
    d0 = vec(a, O0) - vec(b, O0); d4 = vec(a, O4) - vec(b, O4); RES[lab] = boot(d0, vv)
    s0 = fm(boot(d0, vv)) if same else f'{d0.sum():+.0f}'; s4 = fm(boot(d4, vv)) if same else f'{d4.sum():+.1f}'
    P(f'| {lab} | {s0} | {s4} | {agree(a, b, O0)}/{len(ids)} / {agree(a, b, O4)}/{4 * len(ids)} |')
P('\n## 按证据组数拆开（原顺序，同作业）\n'); P('| 证据组数 | 题数 | r0 | own3 | other3 | own3 − other3 [95% 区间] |'); P('|---|---|---|---|---|---|')
for lab, f in (('1 组', lambda n: n == 1), ('2–5 组', lambda n: 2 <= n <= 5), ('6 组以上', lambda n: n >= 6)):
    I = [i for i in ids if f(len(N[i]['ev_groups']))]
    if not I: continue
    v_ = [N[i]['video'] for i in I]; o = vec('本视频片段，只放 3 层 own3', O0, I); x = vec('别的视频片段，只放 3 层 other3', O0, I)
    P(f"| {lab} | {len(I)} | {vec('只用细节库 r0（本作业）', O0, I).sum():.0f} | {o.sum():.0f} | {x.sum():.0f} | {fm(boot(o - x, v_))} |")
P('\n## 按写定的读法（原顺序 own3 − other3）\n'); t = RES['own3 − other3（同作业，主读数）']
P(f'- own3 − other3 = {fm(t)}：' + ('有用' if (t[0] >= 6 and t[1] > 0) else ('线索' if t[0] > 3 else '没有')))
P('\n## 核对\n')
eq = sum(int(N[i]['lg'][f'r0@o{o}'] == A6[i]['lg'][f'r0@o{o}']) for i in ids for o in O4); P(f'- 本作业 r0 与 ovo-136 r0 分数逐位相同 {eq}/{4 * len(ids)}')
P('- 各视频 checks：' + '; '.join(f"{v} r0=cache_ref {x['checks']['r0_equal_cache_ref']}，片段长度 own3 {x['checks']['section_len_per_layer']['own3']}" for v, x in sorted(NV.items())[:2]) + ' …')
bad = [v for v, x in NV.items() if any(x['checks']['section_len_per_layer'][nm][str(li)] != 0 for nm in ('own3', 'other3') for li in (15, 19, 23))]; P(f'- 第 15/19/23 层片段长度不为 0 的视频数：{len(bad)}')
P('\n## 各视频的 GPU / 作业 / 用时（秒）\n'); P('; '.join(f"{v} {x['gpu'].replace('NVIDIA ', '')} {x['job']} {x['total']}" for v, x in sorted(NV.items())))
open(f'{B}/results/r140/an140_out.md', 'w').write('# ovo-140 分析输出（an140.py）\n' + '\n'.join(OUT) + '\n'); print('\n'.join(OUT))
