"""ovo-152 / ovo-153 analysis (argv[1] = 152 or 153) -> results/r15x/an15x_out.md. Rows: full KV, detail store alone (b1), best version (X own, gate 0.2,
carved store + segments); r0 = the carved store of the best-version stream (equal bytes). Answer = argmax over the question's n options (5 letter scores).
Main = original order; supplementary = mean over the cyclic orders the job ran (min(n, 4)). Paired within job, video-clustered bootstrap (10,000, seed 0)."""
import os, json, glob, sys, collections, numpy as np
E = sys.argv[1]; B = os.environ.get('SMT_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT') + '/experiments/ovo_bench'; R = f'{B}/results/r{E}'; SUB = {'152': 'ovo', '153': 'vmme'}[E]; GRP = 'track'
OUT = []; P = lambda *a: OUT.append(' '.join(str(x) for x in a)); Q = {}; V = {}
for f in glob.glob(f'{R}/{SUB}/*.jsonl'):
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'q': Q[x['id']] = x
        elif x.get('kind') == 'video': V[x['video']] = x
ids = sorted(Q); vid = [Q[i]['video'] for i in ids]; am = lambda v: int(np.argmax(v))
def ok(i, k, o): x = Q[i]; n = x['n_opt']; v = x['lg'][f'{k}@o{o}'][:n]; return int(am(v) == (x['gt'] - o) % n)
def vec(k, allo): return np.array([np.mean([ok(i, k, o) for o in (range(min(Q[i]['n_opt'], 4)) if allo else [0])]) for i in ids])
def boot(d, sel=None, n=10000):
    vv = [vid[j] for j in sel] if sel is not None else vid; d = d[sel] if sel is not None else d
    u = sorted(set(vv)); ix = {w: [j for j, z in enumerate(vv) if z == w] for w in u}; S = np.array([d[ix[w]].sum() for w in u]); r = np.random.default_rng(0)
    b = S[r.integers(0, len(u), (n, len(u)))].sum(1); return float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
fm = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
ROWS = [('full', '2B 全部 KV（存储不设上限）'), ('b1', '2B 只用细节库（B1，8K）'), ('g0.2:X:P:own', '最佳版本：细节库（扣出片段区）+ 片段（T002 投影层 + ovo-145 LoRA）')]
if E == '153':   # ovo-153 has no separate b1 stream: the store-alone row is r0 (same stream as the best version, segment section carved out, equal bytes)
    for i in Q: Q[i]['lg'].update({k.replace('r0@', 'b1@'): v for k, v in Q[i]['lg'].items() if k.startswith('r0@')})
    ROWS[1] = ('b1', '2B 只用细节库（8K，与最佳版本同存储总量：扣出片段区、不读片段）')
name = {'152': 'OVO-Bench（回溯 + 实时）', '153': 'Video-MME（不加字幕）'}[E]
P(f'# ovo-{E} 汇总（an152.py {E} 输出）：{name}\n'); P(f'题数 {len(ids)}；视频 {len(V)}；GPU：' + '、'.join(f'{g} {n}' for g, n in collections.Counter(x['gpu'].replace('NVIDIA ', '') for x in V.values()).items()) + '\n')
for nm, allo in (('原选项顺序（主数）', False), ('各选项顺序平均（补充）', True)):
    M = {k: vec(k, allo) for k, _ in ROWS + [('r0', '')]}
    P(f'## {nm}\n'); P('| 读法 | 答对 | 准确率 | 对只用细节库 [95% 区间] | 对全部 KV [95% 区间] |'); P('|---|---|---|---|---|')
    for k, lab in ROWS: P(f'| {lab} | {M[k].sum():.1f} | {100 * M[k].sum() / len(ids):.2f}% | {"–" if k == "b1" else fm(boot(M[k] - M["b1"]))} | {"–" if k == "full" else fm(boot(M[k] - M["full"]))} |')
    P(f'\n最佳版本同一流式里的“扣出片段区、不读片段”：{M["r0"].sum():.1f}；最佳版本 − 它 {fm(boot(M["g0.2:X:P:own"] - M["r0"]))}\n')
    if not allo:
        G = collections.defaultdict(list)
        for j, i in enumerate(ids): G[Q[i][GRP]].append(j)
        P(f'### 按 {GRP}（原顺序答对数 / 题数）\n'); P('| ' + GRP + ' | 题数 | 全部 KV | 只用细节库 | 最佳版本 | 最佳 − 细节库 [95% 区间] |'); P('|---|---|---|---|---|---|')
        for g in sorted(G, key=lambda g: -len(G[g])):
            jj = np.array(G[g]); P(f'| {g} | {len(jj)} | {int(M["full"][jj].sum())} | {int(M["b1"][jj].sum())} | {int(M["g0.2:X:P:own"][jj].sum())} | {fm(boot(M["g0.2:X:P:own"] - M["b1"], jj))} |')
        T = collections.defaultdict(list)
        for j, i in enumerate(ids): T[Q[i]['task']].append(j)
        P('\n### 按题型（原顺序答对数）\n'); P('| 题型 | 题数 | 全部 KV | 只用细节库 | 最佳版本 |'); P('|---|---|---|---|---|')
        for t in sorted(T, key=lambda t: -len(T[t])): jj = np.array(T[t]); P(f'| {t} | {len(jj)} | {int(M["full"][jj].sum())} | {int(M["b1"][jj].sum())} | {int(M["g0.2:X:P:own"][jj].sum())} |')
        P('')
nsg = [Q[i]['lg'].get('nseg', 0) for i in ids]; P(f'提问时已写入的片段数：中位 {int(np.median(nsg))}，为 0 的题 {sum(n == 0 for n in nsg)}（这些题最佳版本 = 扣出片段区的细节库）')
P(f'单视频计时合计 {sum(x["total"] for x in V.values()) / 3600:.2f} 小时')
open(f'{R}/an{E}_out.md', 'w').write('\n'.join(OUT) + '\n'); print('\n'.join(OUT))
