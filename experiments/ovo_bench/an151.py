"""ovo-151 analysis -> results/r151/an151_out.md. Full LVBench, segment-side ablations of the open-source write side, one stream per video.
Main = original order; supplementary = mean of 4 cyclic orders; paired within job, video-clustered bootstrap (10,000, seed 0)."""
import os, json, glob, collections, numpy as np
B = os.environ.get('SMT_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT') + '/experiments/ovo_bench'; R = f'{B}/results/r151'; OUT = []; P = lambda *a: OUT.append(' '.join(str(x) for x in a))
Q = {}; V = {}
for f in glob.glob(f'{R}/lvb/*.jsonl'):
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'q': Q[x['id']] = x
        elif x.get('kind') == 'video': V[x['video']] = x
ids = sorted(Q); vid = [Q[i]['video'] for i in ids]; am = lambda v: int(np.argmax(v))
def ok(i, k, o): v = Q[i]['lg'][f'{k}@o{o}']; return int(am(v) == (Q[i]['gt'] - o) % len(v))
def vec(k, OR): return np.array([np.mean([ok(i, k, o) for o in OR]) for i in ids])
def boot(d, n=10000):
    u = sorted(set(vid)); ix = {w: [j for j, z in enumerate(vid) if z == w] for w in u}; S = np.array([d[ix[w]].sum() for w in u]); r = np.random.default_rng(0)
    b = S[r.integers(0, len(u), (n, len(u)))].sum(1); return float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
fm = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
ROWS = [('g0.2:X:P', '开源版本：T002 投影层 + ovo-145 LoRA，门 0.2'), ('g0.1:X:P', '同上，门 0.1'), ('g0.4:X:P', '同上，门 0.4'), ('g0.2:P:P', '只有 T002 投影层，不加 LoRA，门 0.2'), ('g0.2:O:P', '旧 B：B2 投影层 + ovo-126 LoRA，门 0.2')]
P('# ovo-151 汇总（an151.py 输出）\n'); P(f'题数 {len(ids)} / 1549；视频 {len(V)} / 103；GPU：' + '、'.join(f'{g} {n}' for g, n in collections.Counter(x['gpu'].replace('NVIDIA ', '') for x in V.values()).items()) + '\n')
for nm, OR in (('原选项顺序（主数）', [0]), ('4 种选项顺序平均（补充）', [0, 1, 2, 3])):
    r0 = vec('r0', OR); X = vec('g0.2:X:P:own', OR)
    P(f'## {nm}\n'); P(f'只用细节库（同一流式）：{r0.sum():.1f}（{100 * r0.sum() / len(ids):.2f}%）\n')
    P('| 写入端 | 本视频片段 | 别的视频片段 | 本 − 别 [95% 区间] | 本 − 只用细节库 [95% 区间] | 本视频 − 开源版本本视频 [95% 区间] |' + (' 选第 1 个显示选项（本视频） |' if OR == [0] else '')); P('|---|---|---|---|---|---|' + ('---|' if OR == [0] else ''))
    for k, lab in ROWS:
        o, t = vec(k + ':own', OR), vec(k + ':other', OR); d3 = '–' if k == 'g0.2:X:P' else fm(boot(o - X))
        fo = f' {sum(am(Q[i]["lg"][k + ":own@o0"]) == 0 for i in ids)} |' if OR == [0] else ''
        P(f'| {lab} | {o.sum():.1f} | {t.sum():.1f} | {fm(boot(o - t))} | {fm(boot(o - r0))} | {d3} |' + fo)
    if OR == [0]: P(f'\n只用细节库选第 1 个显示选项：{sum(am(Q[i]["lg"]["r0@o0"]) == 0 for i in ids)} 次')
    P('')
ref = {}
for f in glob.glob(f'{B}/results/r149/lvb/*.jsonl'):
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'q': ref[x['id']] = x
com = [i for i in ids if i in ref]
P(f'跨作业核对（与 ovo-149 同一写入端，原顺序选中一致）：开源版本本视频 {sum(am(Q[i]["lg"]["g0.2:X:P:own@o0"]) == am(ref[i]["lg"]["g0.2:X:P:own@o0"]) for i in com)}/{len(com)}；只用细节库 {sum(am(Q[i]["lg"]["r0@o0"]) == am(ref[i]["lg"]["r0@o0"]) for i in com)}/{len(com)}')
P(f'单视频计时合计 {sum(x["total"] for x in V.values()) / 3600:.2f} 小时')
open(f'{R}/an151_out.md', 'w').write('\n'.join(OUT) + '\n'); print('\n'.join(OUT))
