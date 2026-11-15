"""ovo-123 addition tables (lead 2026-11-15, added after the frozen reading): results/r123/lvb_b (m123b.py: r0, W1 own / other, constant gate
g = 0.1 / 0.2 / 0.4 separate softmax, all in 4 cyclic orders; attention of r0 and of the gated read g = 0.2) aligned by question id with
results/r123/lvb (m123.py). Same scoring and bootstrap as an123.py (20 videos, 5,000 resamples, seed 123). Job noise = the same read in the two
jobs (r0, W1 own, W1 other); W2 vs W1 is compared with it."""
import json, glob, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r123'; L = []; P = L.append
def load(d):
    q, v = {}, []
    for f in sorted(glob.glob(f'{R}/{d}/*.jsonl')):
        for l in open(f): r = json.loads(l); (q.__setitem__(r['id'], r) if r['kind'] == 'q' else v.append(r))
    return q, v
QB, VB = load('lvb_b'); QA, VA = load('lvb'); ids = sorted(set(QB) & set(QA)); rows = [QB[i] for i in ids]
vids = sorted({r['video'] for r in rows}); cl = np.array([vids.index(r['video']) for r in rows])
W5 = np.random.default_rng(123).multinomial(len(vids), [1 / len(vids)] * len(vids), size=5000)
def est(v): v = np.asarray(v, float); b = W5 @ np.bincount(cl, weights=v, minlength=len(vids)); lo, hi = np.percentile(b, [2.5, 97.5]); return v.sum(), lo, hi
f3 = lambda t: f'{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]'
def right(Q, key, avg):
    out = []
    for i in ids:
        r = Q[i]
        if not avg: out.append(float(np.argmax(r['lg'][f'{key}@o0']) == r['gt'])); continue
        S = np.zeros(4)
        for k in range(4): sc = np.array(r['lg'][f'{key}@o{k}'], float); S += sc[[(j - k) % 4 for j in range(4)]]
        out.append(float(np.argmax(S) == r['gt']))
    return np.array(out)
P('# ovo-123 补充（lead 2026-11-15 追加，在事先写定的判读之后）'); P('')
P(f'- {len(ids)} 题，{len(vids)} 个视频；GPU {sorted({v["gpu"].replace("NVIDIA ", "") for v in VB})}；作业 {sorted({v["job"] for v in VB})}；作业内检查 ' + '；'.join(sorted({json.dumps(v['smoke'], ensure_ascii=False) for v in VB if v['smoke']}))); P('')
for avg, lab in ((True, '4 种选项循环顺序平均后计分'), (False, '原选项顺序')):
    r0 = right(QB, 'r0', avg); P(f'## 单独 softmax × 常数门（W1），{lab}；r0 = {int(r0.sum())}（同一作业）'); P('')
    P('| 读法 | 本视频 | 别的视频 | 本视频 − r0 | 本视频 − 别的视频 | r0 对 → 本视频错 / r0 错 → 本视频对 |'); P('|---|---|---|---|---|---|')
    o, x = right(QB, 'W1:own', avg), right(QB, 'W1:other', avg)
    P(f'| 普通 softmax（同一作业重算） | {int(o.sum())} | {int(x.sum())} | {f3(est(o - r0))} | {f3(est(o - x))} | {int(((r0 == 1) & (o == 0)).sum())} / {int(((r0 == 0) & (o == 1)).sum())} |')
    for gv in ('0.1', '0.2', '0.4'):
        o, x = right(QB, f'g{gv}:W1:own', avg), right(QB, f'g{gv}:W1:other', avg)
        P(f'| 常数门 g = {gv} | {int(o.sum())} | {int(x.sum())} | {f3(est(o - r0))} | {f3(est(o - x))} | {int(((r0 == 1) & (o == 0)).sum())} / {int(((r0 == 0) & (o == 1)).sum())} |')
    P('')
P('## 按题型（换序平均）：常数门的本视频 / 别的视频，括号里是相对 r0 的 对→错 / 错→对'); P('')
r0 = right(QB, 'r0', True); A = {k: right(QB, k, True) for k in [f'g{g}:W1:{s}' for g in ('0.1', '0.2', '0.4') for s in ('own', 'other')]}
P('| 题型 | 题数 | r0 | g 0.1 本视频 | g 0.1 别的 | g 0.2 本视频 | g 0.2 别的 | g 0.4 本视频 | g 0.4 别的 |'); P('|---|---|---|---|---|---|---|---|---|')
for t in sorted({r['task'] for r in rows}):
    m = np.array([r['task'] == t for r in rows]); f = lambda k: f"{int(A[k][m].sum())}（{int(((r0 == 1) & (A[k] == 0) & m).sum())} / {int(((r0 == 0) & (A[k] == 1) & m).sum())}）"
    P(f"| {t} | {int(m.sum())} | {int(r0[m].sum())} | " + ' | '.join(f(f'g{g}:W1:{s}') for g in ('0.1', '0.2', '0.4') for s in ('own', 'other')) + ' |')
P('')
P('## 问题最后一个 token 的注意力（原顺序，头平均，全部题平均）'); P('')
P('| 读法 | 层 | 前缀 | 细节库 | 最近窗口 | 问题本身 | 片段区内证据组份额 / 均匀值 |'); P('|---|---|---|---|---|---|---|')
for key, lab in (('r0', 'r0 不读片段'), ('g0.2', '常数门 g = 0.2 本视频：路 1（不含片段区）；路 2 的证据份额')):
    for li in ('3', '7', '11', '15', '19', '23'):
        a = np.array([r['att'][key][li] for r in rows]); m = a.mean(0)
        P(f"| {lab} | {li} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.3f} | {m[4]:.3f} | {(f'{m[5]:.2f}' if a.shape[1] > 5 else '—')} |")
P('')
P('## 作业间噪声与 W2 / W1 的差别（同一题、同一种顺序的每次读：选的字母不同的读数，共 4 × 314 次）'); P('')
def dis(QX, kx, QY, ky): return sum(int(np.argmax(QX[i]['lg'][f'{kx}@o{k}']) != np.argmax(QY[i]['lg'][f'{ky}@o{k}'])) for i in ids for k in range(4))
P('| 比较 | 选的字母不同 | 换序平均答对数（前 / 后） |'); P('|---|---|---|')
for k_, lab in (('r0', 'r0'), ('W1:own', 'W1 本视频'), ('W1:other', 'W1 别的视频')):
    P(f'| 同一读法两次作业：{lab} | {dis(QA, k_, QB, k_)} | {int(right(QA, k_, True).sum())} / {int(right(QB, k_, True).sum())} |')
for s_, lab in (('own', '本视频'), ('other', '别的视频')):
    P(f'| 同一作业 W1 与 W2：{lab} | {dis(QA, "W1:" + s_, QA, "W2:" + s_)} | {int(right(QA, "W1:" + s_, True).sum())} / {int(right(QA, "W2:" + s_, True).sum())} |')
P('')
open(f'{R}/an123b_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
