"""ovo-155 analysis -> results/r155/an155_out.md. Full LVBench. Main = original option order (o0); supplementary = mean of 4 cyclic orders.
Every row vs base in the same job, video-clustered bootstrap (10,000, seed 0). Cross-job reference: ovo-115 full KV 583 / B1 686 (T001, GCP, m115a)."""
import json, glob, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r155'; OUT = []; P = lambda *a: OUT.append(' '.join(str(x) for x in a))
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
ROWS = [('base', 'B1 原版（冻结分数，按头分别选）'), ('Aage', 'A 分数持续累计，按存在时长归一'), ('Adecay', 'A 分数持续累计，半衰期 300 秒'), ('Ashared', 'A 两个 KV 头共用一套选择'), ('A1', 'A1 长期细节放全部 6 层'), ('A1mF', 'A1 + 提问时屏蔽前 3 层长期细节'), ('A1mB', 'A1 + 提问时屏蔽后 3 层长期细节'), ('Q', 'Q 只看问题')]
PAIRS = [('A1mF', 'A1'), ('A1mB', 'A1'), ('A1mF', 'A1mB')]
P('# ovo-155 汇总（an155.py 输出）\n'); P(f'题数 {len(ids)} / 1549；视频 {len(V)} / 103；GPU：' + '、'.join(f'{g} {n}' for g, n in collections.Counter(x['gpu'].replace('NVIDIA ', '') for x in V.values()).items()) + '\n')
for nm, OR in (('原选项顺序（主数）', [0]), ('4 种选项顺序平均（补充）', [0, 1, 2, 3])):
    b0 = vec('base', OR); P(f'## {nm}\n'); P('| 读法 | 答对 | 准确率 | 对原版的差 [95% 区间] |' + (' 选第 1 个显示选项 |' if OR == [0] else '')); P('|---|---|---|---|' + ('---|' if OR == [0] else ''))
    for k, lab in ROWS:
        x = vec(k, OR); d = '–' if k == 'base' else fm(boot(x - b0)); fo = f' {sum(am(Q[i]["lg"][k + "@o0"]) == 0 for i in ids)} |' if OR == [0] else ''
        P(f'| {lab} | {x.sum():.1f} | {100 * x.sum() / len(ids):.2f}% | {d} |' + fo)
    for a_, b_ in PAIRS: P(f'- {a_} − {b_}: {fm(boot(vec(a_, OR) - vec(b_, OR)))}')
    P('')
T = collections.defaultdict(list)
for j, i in enumerate(ids): T[Q[i]['task']].append(j)
P('## 按题型（原顺序答对数）\n'); P('| 题型 | 题数 | ' + ' | '.join(k for k, _ in ROWS) + ' |'); P('|---|---|' + '---|' * len(ROWS))
M = {k: vec(k, [0]) for k, _ in ROWS}
for t in sorted(T, key=lambda t: -len(T[t])): P(f'| {t} | {len(T[t])} | ' + ' | '.join(str(int(M[k][T[t]].sum())) for k, _ in ROWS) + ' |')
P('\n跨作业参照（ovo-115，T001，GCP，m115a 脚本）：全部 KV 583，B1 686。')
sm = [x['smoke'] for x in V.values() if x.get('smoke')]; P(f'冒烟核对（首个视频）：{json.dumps(sm[:1], ensure_ascii=False)}')
P(f'各变体每层长期条目数（中位视频）：' + json.dumps({k: sorted((x["old_per_layer"][k] for x in V.values()), key=sum)[len(V) // 2] for k in ("base", "Aage", "Adecay", "Ashared", "A1")}))
P(f'单视频计时合计 {sum(x["total"] for x in V.values()) / 3600:.2f} 小时')
open(f'{R}/an155_out.md', 'w').write('\n'.join(OUT) + '\n'); print('\n'.join(OUT))
