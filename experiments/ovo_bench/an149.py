"""ovo-149 analysis -> results/r149/an149_out.md. Full LVBench 1,549 q / 103 videos. Main = original option order (o0) correct; supplementary = mean over
the 4 cyclic orders. Rows: r0 = detail store alone; own = + ovo-145 segments (gate 0.2, prefix-state write); other = other video's segments. Paired
differences with a video-clustered bootstrap (10,000 draws, seed 0). Per task type. 20-video subset (data/qsel51.json) vs ovo-145 / ovo-130 files (argmax
agreement, same keys)."""
import json, glob, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r149'; OUT = []; P = lambda *a: OUT.append(' '.join(str(x) for x in a))
Q = {}; V = {}
for f in glob.glob(f'{R}/lvb/*.jsonl'):
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'q': Q[x['id']] = x
        elif x.get('kind') == 'video': V[x['video']] = x
ids = sorted(Q); vid = [Q[i]['video'] for i in ids]; K = {'r0': 'r0', 'own': 'g0.2:X:P:own', 'other': 'g0.2:X:P:other'}
am = lambda v: int(np.argmax(v))
def ok(i, k, o): v = Q[i]['lg'][f'{k}@o{o}']; return int(am(v) == (Q[i]['gt'] - o) % len(v))
def vec(k, orders, sub=None): return np.array([np.mean([ok(i, K[k], o) for o in orders]) for i in (sub or ids)])
def boot(d, vv, n=10000):
    u = sorted(set(vv)); ix = {w: [j for j, z in enumerate(vv) if z == w] for w in u}; S = np.array([d[ix[w]].sum() for w in u]); r = np.random.default_rng(0)
    b = S[r.integers(0, len(u), (n, len(u)))].sum(1); return float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
fm = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
P('# ovo-149 汇总（an149.py 输出）\n'); P(f'题数 {len(ids)} / 1549；视频 {len(V)} / 103；GPU：' + '、'.join(f'{g} {n}' for g, n in collections.Counter(x['gpu'].replace('NVIDIA ', '') for x in V.values()).items()) + '\n')
for nm, OR in (('原选项顺序（主数）', [0]), ('4 种选项顺序平均（补充）', [0, 1, 2, 3])):
    r0, ow, ot = vec('r0', OR), vec('own', OR), vec('other', OR); n = len(ids)
    P(f'## {nm}\n'); P('| 读法 | 答对 | 准确率 |'); P('|---|---|---|')
    for lab, x in (('只用细节库', r0), ('+ 本视频片段（ovo-145 写入端）', ow), ('+ 别的视频片段', ot)): P(f'| {lab} | {x.sum():.1f} | {100 * x.sum() / n:.2f}% |')
    P(f'\n本视频 − 只用细节库 {fm(boot(ow - r0, vid))}；本视频 − 别的视频 {fm(boot(ow - ot, vid))}；别的视频 − 只用细节库 {fm(boot(ot - r0, vid))}（按 {len(V)} 个视频聚类）\n')
    if OR == [0]:
        P('选第 1 个显示选项（次）：只用细节库 %d，本视频 %d，别的视频 %d\n' % tuple(sum(am(Q[i]['lg'][f'{K[k]}@o0']) == 0 for i in ids) for k in ('r0', 'own', 'other')))
        T = collections.defaultdict(list)
        for j, i in enumerate(ids): T[Q[i]['task']].append(j)
        P('### 按题型（原顺序）\n'); P('| 题型 | 题数 | 只用细节库 | 本视频 | 别的视频 | 本 − 细节库 | 本 − 别 |'); P('|---|---|---|---|---|---|---|')
        for t in sorted(T, key=lambda t: -len(T[t])):
            jj = T[t]; P(f'| {t} | {len(jj)} | {int(r0[jj].sum())} | {int(ow[jj].sum())} | {int(ot[jj].sum())} | {int(ow[jj].sum() - r0[jj].sum()):+d} | {int(ow[jj].sum() - ot[jj].sum()):+d} |')
        P('')
S20 = set(json.load(open(f'{B}/data/qsel51.json'))['videos']); sub = [i for i in ids if Q[i]['video'] in S20]
def rdd(d):
    out = {}
    for f in glob.glob(f'{B}/{d}/*.jsonl'):
        for l in open(f):
            x = json.loads(l)
            if x.get('kind') == 'q': out[x['id']] = x
    return out
O145 = rdd('results/r145/lvb'); O130 = rdd('results/r130/lvb')
if sub:
    s0 = lambda k: int(sum(ok(i, K[k], 0) for i in sub))
    P(f'## 20 个视频子集（{len(sub)} 题，原顺序）\n')
    P(f'本作业：只用细节库 {s0("r0")}，本视频 {s0("own")}，别的视频 {s0("other")}（别的视频的配对与 ovo-145 不同：这里按 103 个视频排序取下一个）。')
    P(f'ovo-145 文件：本视频 {sum(int(am(O145[i]["lg"]["g0.2:X:P:own@o0"]) == O145[i]["gt"]) for i in sub if i in O145)}；ovo-130 文件只用细节库 {sum(int(am(O130[i]["lg"]["r0@o0"]) == O130[i]["gt"]) for i in sub if i in O130)}。')
    P(f'选中选项一致：本视频 vs ovo-145 {sum(am(Q[i]["lg"]["g0.2:X:P:own@o0"]) == am(O145[i]["lg"]["g0.2:X:P:own@o0"]) for i in sub if i in O145)}/{len(sub)}；只用细节库 vs ovo-130 {sum(am(Q[i]["lg"]["r0@o0"]) == am(O130[i]["lg"]["r0@o0"]) for i in sub if i in O130)}/{len(sub)}\n')
tt = [x['total'] for x in V.values()]; P(f'每视频耗时合计 {sum(tt) / 3600:.2f} 小时（GPU 上的单视频计时之和，不含模型加载）')
open(f'{R}/an149_out.md', 'w').write('\n'.join(OUT) + '\n'); print('\n'.join(OUT))
