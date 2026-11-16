"""ovo-133 analysis: prints every table of the report to results/r133/an133_out.md. Clustered bootstrap by video (10,000 draws, seed 0).
Single segment (evidence only): results/r126/eval/a_{lvb,val}.jsonl (ovo-126 LoRA, B2) vs results/r133/eval/a133_{lvb,val}.jsonl (new LoRA).
Full system (8K detail store + section, separate softmax x 0.2, stream-state write): existing ovo-126-LoRA runs r127 (g0.2:N), r128 (c0.2), r129 full (g0.2:O);
prefix-state write r130 (g0.2:O:P, shown apart); new LoRA r133/full (g0.2:X)."""
import json, glob, os, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OUT = []
P = lambda *a: OUT.append(' '.join(str(x) for x in a))
def rd(f):
    return {x['id']: x for x in map(json.loads, open(f)) if x.get('kind') == 'q'} if os.path.exists(f) else None
def rdd(d):
    Q = {}
    for f in glob.glob(f'{B}/{d}/*.jsonl'):
        for l in open(f):
            x = json.loads(l)
            if x.get('kind') == 'q': Q[x['id']] = x
    return Q or None
am = lambda v: int(np.argmax(v))
def ok(x, k, o): v = x['lg'][f'{k}@o{o}']; return int(am(v) == (x['gt'] - o) % len(v))
def has(x, k): return f'{k}@o0' in x['lg']
def nord(x): return len(x['lg'][[k for k in x['lg'] if k.endswith('@o0')][0]])
def vec(Q, ids, k, orders): return np.array([np.mean([ok(Q[i], k, o) for o in orders]) for i in ids])
rng = np.random.default_rng(0)
def boot(d, vids, n=10000):
    u = sorted(set(vids)); ix = {v: [j for j, w in enumerate(vids) if w == v] for v in u}; S = np.array([d[ix[v]].sum() for v in u]); r = np.random.default_rng(0)
    b = S[r.integers(0, len(u), (n, len(u)))].sum(1); return float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
fm = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
f1 = lambda x: f'{x:.1f}'.rstrip('0').rstrip('.') if abs(x - round(x)) > 1e-9 else str(int(round(x)))
# ---------------- 1 single segment
for S_, N_ in (('lvb', 'LVBench 314'), ('val', 'VideoMarathon 验证 209')):
    A = rd(f'{B}/results/r126/eval/a_{S_}.jsonl'); Nw = rd(f'{B}/results/r133/eval/a133_{S_}.jsonl'); Nb = rd(f'{B}/results/r133/eval/a133_best_{S_}.jsonl')
    P(f'\n## 单段（只给证据段）：{N_}\n'); ids = sorted(A); vids = [A[i]['video'] for i in ids]
    rows = [('ovo-126 的 LoRA（已有文件，作业 35134742）', A)] + ([('ovo-133 新 LoRA（最后一步）', Nw)] if Nw else []) + ([('ovo-133 新 LoRA（验证最好一步）', Nb)] if Nb else [])
    P('| LoRA | 选项顺序 | 只给问题 | 读本视频证据段 | 读别的视频的段 | 本 − 别 [95% 区间] |'); P('|---|---|---|---|---|---|')
    for nm, Q in rows:
        for on, od in (('原顺序', [0]), ('4 种顺序平均', None)):
            orders = od or list(range(min(nord(Q[i]) for i in ids)))
            if od is None: own = vec(Q, ids, 'own', [0, 1, 2, 3]) if S_ == 'lvb' else np.array([np.mean([ok(Q[i], 'own', o) for o in range(nord(Q[i]))]) for i in ids])
            if od is None and S_ == 'val':
                g = lambda k: np.array([np.mean([ok(Q[i], k, o) for o in range(nord(Q[i]))]) for i in ids]); own, oth, non = g('own'), g('other'), g('none')
            else: own, oth, non = vec(Q, ids, 'own', orders), vec(Q, ids, 'other', orders), vec(Q, ids, 'none', orders)
            P(f'| {nm} | {on} | {f1(non.sum())} | {f1(own.sum())} | {f1(oth.sum())} | {fm(boot(own - oth, vids))} |')
    if Nw:
        P(''); 
        for on, od in (('原顺序', [0]), ('4 种顺序平均', [0, 1, 2, 3])):
            g = lambda Q, k: np.array([np.mean([ok(Q[i], k, o) for o in (od if S_ == 'lvb' or od == [0] else range(nord(Q[i])))]) for i in ids])
            d_own = g(Nw, 'own') - g(A, 'own'); d_oo = (g(Nw, 'own') - g(Nw, 'other')) - (g(A, 'own') - g(A, 'other')); d_oth = g(Nw, 'other') - g(A, 'other')
            P(f'- {on}，新 − ovo-126：读本视频 {fm(boot(d_own, vids))}；读别的视频 {fm(boot(d_oth, vids))}；（本 − 别）之差 {fm(boot(d_oo, vids))}')
# ---------------- 2 full system
R = [('ovo-127', 'results/r127/lvb', 'g0.2:N', 'S'), ('ovo-128', 'results/r128/eval/lvb', 'c0.2', 'S'), ('ovo-129', 'results/r129/full', 'g0.2:O', 'S'), ('ovo-130', 'results/r130/lvb', 'g0.2:O:P', 'P'), ('ovo-133', 'results/r133/full', 'g0.2:X', 'S')]
D = {r: rdd(d) for r, d, k, w in R}; ids = sorted(D['ovo-127']); vids = [D['ovo-127'][i]['video'] for i in ids]; KEY = {r: k for r, d, k, w in R}
P('\n## 完整系统（细节库 8K + 片段区 51 组，单独 softmax × 门 0.2），LVBench 314\n')
P('| 来源 | LoRA | 写入 | 只用细节库（同作业） | 读本视频片段 | 读别的视频片段 | 本 − 别 [95% 区间] | 选项顺序 |'); P('|---|---|---|---|---|---|---|---|')
OO = {}
for r, d, k, w in R:
    Q = D[r]
    if not Q: continue
    for on, od in (('原顺序', [0]), ('4 种顺序平均', [0, 1, 2, 3])):
        own, oth = vec(Q, ids, f'{k}:own', od), vec(Q, ids, f'{k}:other', od); r0 = vec(Q, ids, 'r0', od) if has(Q[ids[0]], 'r0') else None
        OO[(r, on)] = own - oth
        P(f"| {r} | {'ovo-133 新 LoRA' if r == 'ovo-133' else 'ovo-126 的 LoRA'} | {'视频流状态' if w == 'S' else '提示前缀状态'} | {f1(r0.sum()) if r0 is not None else '—'} | {f1(own.sum())} | {f1(oth.sum())} | {fm(boot(own - oth, vids))} | {on} |")
for on in ('原顺序', '4 种顺序平均'):
    Bm = np.mean([OO[(r, on)] for r in ('ovo-127', 'ovo-128', 'ovo-129')], 0); P(f'\nB（ovo-126 的 LoRA，视频流状态写入，ovo-127/128/129 三次平均），{on}：本 − 别 {fm(boot(Bm, vids))}')
    if ('ovo-133', on) in OO: P(f'新 LoRA − B，（本 − 别）之差，{on}：{fm(boot(OO[("ovo-133", on)] - Bm, vids))}')
# position distribution
P('\n## 被选中的显示位置（4 种顺序 × 314 题 = 1,256 次）\n'); P('| 来源 | 读法 | 第 1 个 | 第 2 个 | 第 3 个 | 第 4 个 |'); P('|---|---|---|---|---|---|')
g0 = D['ovo-127']; c = collections.Counter((g0[i]['gt'] - o) % 4 for i in ids for o in range(4)); P(f"| — | 正确答案所在位置 | {' | '.join(str(c[j]) for j in range(4))} |")
for r, d, k, w in R:
    Q = D[r]
    if not Q: continue
    for kk, nm in ([('r0', '只用细节库')] if has(Q[ids[0]], 'r0') else []) + [(f'{k}:own', '读本视频片段'), (f'{k}:other', '读别的视频片段')]:
        c = collections.Counter(am(Q[i]['lg'][f'{kk}@o{o}']) for i in ids for o in range(4)); P(f"| {r} | {nm} | {' | '.join(str(c[j]) for j in range(4))} |")
for S_ in ('lvb',):
    for nm, f in (('ovo-126', 'results/r126/eval/a_lvb.jsonl'), ('ovo-133', 'results/r133/eval/a133_lvb.jsonl')):
        Q = rd(f'{B}/{f}')
        if not Q: continue
        for kk, lab in (('none', '单段·只给问题'), ('own', '单段·读本视频证据段'), ('other', '单段·读别的视频的段')):
            c = collections.Counter(am(Q[i]['lg'][f'{kk}@o{o}']) for i in ids for o in range(4)); P(f"| {nm} | {lab} | {' | '.join(str(c[j]) for j in range(4))} |")
# training curves
P('\n## 训练中的验证（209 题，原顺序，读本视频 / 读别的视频 / 只给问题）\n'); P('| 更新次数 | ovo-126 | ovo-133 |'); P('|---|---|---|')
V = {n: {r['step']: r for r in map(json.loads, open(f'{B}/results/{n}/L/val.jsonl'))} for n in ('r126', 'r133') if os.path.exists(f'{B}/results/{n}/L/val.jsonl')}
for s in sorted(V['r126']):
    f = lambda n: (f"{V[n][s]['own']} / {V[n][s]['other']} / {V[n][s]['none']}" if n in V and s in V[n] else '—'); P(f'| {s} | {f("r126")} | {f("r133")} |')
open(f'{B}/results/r133/an133_out.md', 'w').write('# ovo-133 分析输出（an133.py）\n' + '\n'.join(OUT) + '\n'); print('\n'.join(OUT))

