"""ovo-112 summary tables (results/r112/run/<target>.jsonl from m112.py). One copy per question id (209): the copy from the stream whose target is
the question's video, else the first stream (as analysis_ovo111/stats_design/sd_dedup_video.py). Intervals: 95% bootstrap over the question's
video (stem), 5,000 multinomial resamples. Hard questions = question-only wrong and the no-segment read of the same budget/condition wrong."""
import json, glob, os, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r112/run'; OUT = f'{B}/results/r112/an112_out.md'
rows = [json.loads(l) for f in sorted(glob.glob(f'{D}/*.jsonl')) for l in open(f)]; Q = [r for r in rows if r['kind'] == 'q']; SR = [r for r in rows if r['kind'] == 'stream']
byid = collections.defaultdict(list)
for r in Q: byid[r['id']].append(r)
ids = sorted(byid); pref = {i: next((r for r in byid[i] if r['is_target'] == 1), byid[i][0]) for i in ids}; R = [pref[i] for i in ids]
stems = sorted(set(r['stem'] for r in R)); cl = np.array([stems.index(r['stem']) for r in R]); NS = len(stems)
W = np.random.default_rng(112).multinomial(NS, [1 / NS] * NS, size=5000)
def est(v, m=None):
    v = np.asarray(v, float) * (1 if m is None else m); b = W @ np.bincount(cl, weights=v, minlength=NS); lo, hi = np.percentile(b, [2.5, 97.5]); return f'{v.sum():+.0f} [{lo:+.0f}, {hi:+.0f}]'
L = []; P = L.append
CONDS = [('2048', '', '2K 不删'), ('2048', 'del_', '2K 删证据段细节'), ('8192', '', '8K 不删')]
NM = [('none', '不读片段'), ('own', '读本视频（参照）'), ('other', '读别的视频（伙伴 WeMM，本视频快照写入）'), ('mean', '平均段'),
      ('shuf1', 'A1 本视频段打乱槽位（种子 1）'), ('shuf2', 'A1 本视频段打乱槽位（种子 2）'), ('far', 'A2 证据组换成最远的本视频组'), ('evx', 'A3 只把证据组换成别的视频同槽位段'),
      ('evonly_x', 'A4 只留证据组是本视频，其余为别的视频'), ('evonly_m', 'A5 只留证据组是本视频，其余为平均段'),
      ('bdo', 'B 配对视频 WeMM × 本视频快照'), ('bod', 'B 本视频 WeMM × 配对视频快照'), ('bdd', 'B 配对视频 WeMM × 配对视频快照'), ('bop', 'B 本视频 WeMM × 只含前缀的快照')]
def right(k): return np.array([float(k in r['lg'] and np.argmax(r['lg'][k]) == r['gt']) for r in R])
def has(k): return np.array([k in r['lg'] for r in R])
qo = right('qonly')
P(f'# ovo-112 汇总（{len(Q)} 行 → 去重 {len(R)} 题，{NS} 个视频聚类；{len(SR)} 条流）'); P('')
P('- GPU：' + '，'.join(f"{s['target']} {s['gpu'].replace('NVIDIA ', '')} {s['total']:.0f}s" for s in SR))
CHK = {json.dumps(s['checks'], sort_keys=True) for s in SR}; P(f'- 冒烟检查（每个作业第一条流）：{len(CHK)} 种结果'); [P(f'  - {c}') for c in CHK]
P(f'- 只给问题答对 {int(qo.sum())}/{len(R)}'); P('')
for bud, pre, nm in CONDS:
    rn = right(f'{pre}none_{bud}'); ro = right(f'{pre}own_{bud}'); hard = (qo == 0) & (rn == 0)
    P(f'## {nm}（难题 {int(hard.sum())} 题：只给问题答错且本条件下不读片段也答错）'); P('')
    P(f'| 读法 | 答对（{len(R)}） | − 读本视频 | − 不读片段 | 难题答对 | 难题：− 读本视频 | 难题：− 不读片段 |'); P('|---|---|---|---|---|---|---|')
    for k, lab in NM:
        key = f'{pre}{k}_{bud}'; h = has(key)
        if not h.all(): P(f'| {lab} | 缺 {int((~h).sum())} 题 | | | | | |'); continue
        rk = right(key)
        P(f'| {lab} | {int(rk.sum())} | {est(rk - ro) if k != "own" else "—"} | {est(rk - rn) if k != "none" else "—"} | {int(rk[hard].sum())} | {est(rk - ro, hard) if k != "own" else "—"} | {est(rk - rn, hard) if k != "none" else "—"} |')
    P('')
    # C: option orders
    P(f'### {nm}：换选项顺序（循环 k 次；4 种顺序的分数按原选项取平均后计分）'); P('')
    P('| 读法 | 原顺序 | 顺序 1 | 顺序 2 | 顺序 3 | 4 种顺序平均分计分 | 平均分计分 − 不读（平均分计分） | 平均分计分 − 读本视频（平均分计分） | 难题：平均分计分 | 预测字母 A/B/C/D（原顺序，4 选项题） | 预测字母（顺序 1/2/3 合计） |'); P('|---|---|---|---|---|---|---|---|---|---|---|')
    AV = {}
    for k in ('none', 'own', 'other', 'mean'):
        per = []; avg = []; let0 = np.zeros(4, int); letk = np.zeros(4, int)
        for r in R:
            n = r['n_opt']; S = np.zeros(n); ok = []
            for kk in range(n):
                sc = np.array(r['lg'][f'{pre}{k}_{bud}' if kk == 0 else f'{pre}{k}@o{kk}_{bud}'], float); S += sc[[(j - kk) % n for j in range(n)]]
                ok.append(int(np.argmax(sc) == (r['gt'] - kk) % n))
                if n == 4: (let0 if kk == 0 else letk)[int(np.argmax(sc))] += 1
            per.append(ok + [np.nan] * (4 - n)); avg.append(float(np.argmax(S) == r['gt']))
        per = np.array(per); AV[k] = np.array(avg)
        P(f"| {k} | " + ' | '.join(str(int(np.nansum(per[:, j]))) for j in range(4)) + f" | {int(AV[k].sum())} | {est(AV[k] - AV['none']) if k != 'none' else '—'} | {est(AV[k] - AV['own']) if k not in ('none', 'own') else '—'} | {int(AV[k][hard].sum())} | {'/'.join(map(str, let0))} | {'/'.join(map(str, letk))} |")
    P(f"- 2 选项题 {sum(r['n_opt'] == 2 for r in R)} 道只有 2 种顺序；顺序 3 一列只计 4 选项题。正确答案字母分布（原顺序，4 选项题）：" + '/'.join(str(sum(1 for r in R if r['n_opt'] == 4 and r['gt'] == j)) for j in range(4)))
    P('')

# split: correct option is the longest option (characters) vs not
QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
lon = np.array([float(int(np.argmax([len(o) for o in QF[r['id']]['options']])) == r['gt']) for r in R])
P(f'## 补充：按“正确选项是不是最长的选项”分开（最长 {int(lon.sum())} 题 / 其余 {int((1 - lon).sum())} 题；读法相对不读片段的多答对题数，原顺序）'); P('')
P('| 条件 | 读法 | 最长：答对 / 不读答对 | 最长：− 不读 | 其余：答对 / 不读答对 | 其余：− 不读 |'); P('|---|---|---|---|---|---|')
for bud, pre, nm in CONDS:
    rn = right(f'{pre}none_{bud}')
    for k, lab in (('own', '读本视频'), ('bdd', 'B 配对视频 WeMM × 配对视频快照'), ('bop', 'B 本视频 WeMM × 只含前缀的快照'), ('mean', '平均段')):
        rk = right(f'{pre}{k}_{bud}')
        P(f'| {nm} | {lab} | {int(rk[lon == 1].sum())} / {int(rn[lon == 1].sum())} | {est(rk - rn, lon)} | {int(rk[lon == 0].sum())} / {int(rn[lon == 0].sum())} | {est(rk - rn, 1 - lon)} |')
P('')
# agreement with ovo-111 diagnosis (same checkpoint, other job)
D1 = {(r['target'], r['id']): r for f in glob.glob(f'{B}/results/r111/train/diag_step150/*.jsonl') for r in map(json.loads, open(f)) if r['kind'] == 'q'}
agree = collections.Counter(); tot = 0
for r in Q:
    d = D1.get((r['target'], r['id']))
    if d is None: continue
    tot += 1
    for k in ('none_2048', 'own_2048', 'other_2048', 'mean_2048', 'del_own_2048', 'own_8192'):
        agree[k] += int(np.argmax(r['lg'][k]) == np.argmax(d['lg'][k]))
P(f'- 与 ovo-111 第 150 步诊断作业（另一作业）同一读法的预测是否一致（{tot} 行）：' + '，'.join(f'{k} {v}' for k, v in agree.items()))
P(f"- 合计 {sum(s['total'] for s in SR) / 3600:.2f} GPU 小时（只计每条流的读写时间，不含模型加载；作业墙钟见报告）")
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
