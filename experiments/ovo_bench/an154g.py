"""ovo-154 analysis -> results/r154/an154g_out.md. OVO-Bench backward + real-time (1,468 q), each question read at its own time.
Merges ovo-152 rows (full KV, B1 8K, best version) with ovo-154 8K baselines (Brec = keep newest, Brand = random keep), same videos/questions.
Main = original option order. Paired, video-clustered bootstrap (10,000, seed 0). Official-style score = per track mean of task accuracies, then mean of tracks."""
import os, json, glob, collections, numpy as np
B = os.environ.get('SMT_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT') + '/experiments/ovo_bench'; OUT = []; P = lambda *a: OUT.append(' '.join(str(x) for x in a))
Q = {}
for e, sub in (('152', 'ovo'), ('154', 'ovo')):
    for f in glob.glob(f'{B}/results/r{e}/{sub}/*.jsonl'):
        for l in open(f):
            x = json.loads(l)
            if x.get('kind') != 'q': continue
            if x['id'] in Q: assert Q[x['id']]['gt'] == x['gt'] and Q[x['id']]['video'] == x['video']; Q[x['id']]['lg'].update(x['lg'])
            else: Q[x['id']] = x
NG = 0
for f in glob.glob(f'{B}/results/r154/ovo_g/*.jsonl'):   # ovo-154g: GPU-matched rerun of Brec/Brand overrides ovo-154
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'q': Q[x['id']]['lg'].update(x['lg']); NG += 1
ids = sorted(Q); vid = [Q[i]['video'] for i in ids]
P_ = None
ROWS = [('full', '全部 KV（不设上限，仅作参考）'), ('Brec', '8K：只留最新'), ('Brand', '8K：随机留'), ('b1', '8K：细节库（按后续注意力留存）'), ('g0.2:X:P:own', '8K：细节库 + 片段（最佳版本）')]
miss = [i for i in ids if not all(f'{k}@o0' in Q[i]['lg'] for k, _ in ROWS)]; assert not miss, len(miss)
ok = lambda i, k: int(np.argmax(Q[i]['lg'][f'{k}@o0'][:Q[i]['n_opt']]) == Q[i]['gt'])
M = {k: np.array([ok(i, k) for i in ids]) for k, _ in ROWS}
def boot(d, n=10000):
    u = sorted(set(vid)); ix = collections.defaultdict(list)
    for j, w in enumerate(vid): ix[w].append(j)
    S = np.array([d[ix[w]].sum() for w in u]); b = S[np.random.default_rng(0).integers(0, len(u), (n, len(u)))].sum(1)
    return f'{d.sum():+d} [{np.percentile(b, 2.5):+.0f}, {np.percentile(b, 97.5):+.0f}]'
trk = collections.defaultdict(lambda: collections.defaultdict(list))
for j, i in enumerate(ids): trk[Q[i]['track']][Q[i]['task']].append(j)
def off(k):
    r = {t: 100 * np.mean([M[k][jj].mean() for jj in trk[t].values()]) for t in trk}; return r, np.mean(list(r.values()))
P(f'# ovo-154 汇总（an154.py 输出）：OVO-Bench 回溯 + 实时，8K 同预算对照\n'); P(f'题数 {len(ids)}；视频 {len(set(vid))}；其中按原卡型重跑的题 {NG}\n')
P('| 读法 | 答对 | 准确率 | 对细节库 [95% 区间] | 实时（官方口径） | 回溯（官方口径） | 平均（官方口径） |'); P('|---|---|---|---|---|---|---|')
for k, lab in ROWS:
    r, a = off(k); P(f'| {lab} | {M[k].sum()} | {100 * M[k].mean():.2f}% | {"–" if k == "b1" else boot(M[k] - M["b1"])} | {r["realtime"]:.2f} | {r["backward"]:.2f} | {a:.2f} |')
P('\n## 按题型（答对数 / 题数）\n'); P('| 分类 | 题型 | 题数 | ' + ' | '.join(l for _, l in ROWS) + ' |'); P('|---|---|---|' + '---|' * len(ROWS))
for t in trk:
    for task, jj in sorted(trk[t].items()): jj = np.array(jj); P(f'| {t} | {task} | {len(jj)} | ' + ' | '.join(str(M[k][jj].sum()) for k, _ in ROWS) + ' |')
open(f'{B}/results/r154/an154g_out.md', 'w').write('\n'.join(OUT) + '\n'); print('\n'.join(OUT))
