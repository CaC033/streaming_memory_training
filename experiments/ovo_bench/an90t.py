"""ovo-90 training analysis: held-out 10 streams (200 q). Prints tables -> results/r90/an90t_out.md"""
import json, glob, os, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r90/runs'
RUNS = [('c25_m8', '25 条流，m=8，30 秒块'), ('c50_m8', '50 条流，m=8，30 秒块'), ('c100_m8', '100 条流，m=8，30 秒块'), ('c100_m1', '100 条流，m=1，30 秒块'),
        ('c100_m4', '100 条流，m=4，30 秒块'), ('c100_m16', '100 条流，m=16，30 秒块'), ('c100_m8_wins', '100 条流，m=8，按片段窗口'), ('overfit_m8', '过拟合：10 条训练流自测，m=8，按片段窗口')]
rng = np.random.default_rng(90)
def boot(d, g):
    u = sorted(set(g)); ix = {s: np.where(g == s)[0] for s in u}; e = d.sum(); bs = [sum(d[ix[u[j]]].sum() for j in rng.integers(0, len(u), len(u))) for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
def bootm(d, g):
    u = sorted(set(g)); ix = {s: np.where(g == s)[0] for s in u}; bs = []
    for _ in range(10000):
        sel = np.concatenate([ix[u[j]] for j in rng.integers(0, len(u), len(u))]); bs.append(d[sel].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]'
L = []; P = L.append
P('## 表 1 留出 10 条流（200 题）：训练后学生 vs 不读片段的学生（最后一步；括号内为按流自助的 95% 区间）'); P('')
P('| 训练 | 步数 | 隐藏距离 不读→读（差） | 选项 KL 不读→读 | 与教师答案一致 不读→读 | 答对 教师 / 不读 / 读（差） | 只读对 / 只不读对 | 最好一步的隐藏距离（步） |'); P('|---|---|---|---|---|---|---|---|')
S = {}
for nm, lab in RUNS:
    f = f'{D}/{nm}/eval.jsonl'
    if not os.path.exists(f): continue
    E = [json.loads(l) for l in open(f)]; last = E[-1]; best = min(E, key=lambda e: e['hd_seg'])
    R = [json.loads(l) for l in open(f'{D}/{nm}/perq_step{last["step"]}.jsonl')]; g = np.array([r['stream'] for r in R])
    hd = np.array([r['hd1'] - r['hd0'] for r in R]); kl = np.array([r['kl1'] - r['kl0'] for r in R])
    c0 = np.array([r['p0'] == r['gt'] for r in R], float); c1 = np.array([r['p1'] == r['gt'] for r in R], float)
    P(f"| {lab} | {last['step']} | {last['hd_noseg']:.4f} → {last['hd_seg']:.4f}（{bootm(hd, g)}） | {last['kl_noseg']:.3f} → {last['kl_seg']:.3f} | {last['agree_noseg']:.3f} → {last['agree_seg']:.3f} | "
      f"{last['right_teacher']} / {last['right_noseg']} / {last['right_seg']}（{boot(c1 - c0, g)}） | {int(((c1 - c0) > 0).sum())} / {int(((c1 - c0) < 0).sum())} | {best['hd_seg']:.4f}（{best['step']}） |")
    S[nm] = dict(last=last, best_step=best['step'], best_hd=best['hd_seg'])
P(''); P('## 表 2 每次评估的隐藏距离（读片段；不读片段的值在表 1）'); P('')
for nm, lab in RUNS:
    f = f'{D}/{nm}/eval.jsonl'
    if os.path.exists(f): P(f'- {lab}：' + '，'.join(f"{e['step']} 步 {e['hd_seg']:.4f}/一致 {e['agree_seg']:.3f}/答对 {e['right_seg']}" for e in map(json.loads, open(f))))
P(''); P('## 表 3 按题目来源（100 条流 m=8 30 秒块，最后一步）'); P('')
nm = 'c100_m8'
if os.path.exists(f'{D}/{nm}/eval.jsonl'):
    last = [json.loads(l) for l in open(f'{D}/{nm}/eval.jsonl')][-1]; R = [json.loads(l) for l in open(f'{D}/{nm}/perq_step{last["step"]}.jsonl')]
    for role in ('evidence', 'filler'):
        Rr = [r for r in R if r['role'] == role]
        P(f"- {role}（{len(Rr)} 题）：隐藏距离 {np.mean([r['hd0'] for r in Rr]):.4f} → {np.mean([r['hd1'] for r in Rr]):.4f}；一致 {np.mean([r['p0'] == r['teacher'] for r in Rr]):.3f} → {np.mean([r['p1'] == r['teacher'] for r in Rr]):.3f}；"
          f"答对 教师 {sum(r['teacher'] == r['gt'] for r in Rr)} / 不读 {sum(r['p0'] == r['gt'] for r in Rr)} / 读 {sum(r['p1'] == r['gt'] for r in Rr)}")
    tw = [r for r in R if r['teacher'] == r['gt'] and r['p0'] != r['gt']]
    P(f"- 教师对、不读片段错的 {len(tw)} 题：读片段后答对 {sum(r['p1'] == r['gt'] for r in tw)}；教师错、不读对的 {sum(r['teacher'] != r['gt'] and r['p0'] == r['gt'] for r in R)} 题：读片段后仍对 {sum(r['teacher'] != r['gt'] and r['p0'] == r['gt'] and r['p1'] == r['gt'] for r in R)}")
open(f'{B}/results/r90/an90t_out.md', 'w').write('\n'.join(L) + '\n'); json.dump(S, open(f'{B}/results/r90/summary90t.json', 'w'), indent=1); print('\n'.join(L))
