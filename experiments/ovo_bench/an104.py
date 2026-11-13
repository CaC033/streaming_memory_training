"""ovo-104 analysis -> results/r104/an104_out.md: warm-up validation table and LVBench 314 reads (same job per video).
Counts = questions right (argmax of 4 letter scores == gt). Paired differences: 95% bootstrap over the 20 videos (10,000)."""
import json, glob, sys, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = sys.argv[1] if len(sys.argv) > 1 else 'results/r104/lvb_warm'
L = []; P = L.append; rng = np.random.default_rng(104)
P('## 表 1 热身验证（验证视频 400 段，离线 KV-only 读）：正确描述的平均交叉熵（每 token）'); P('')
P('| 检查点 | 读本段 | 读别的视频的段 | 不读段 | 本段更低的段数 |'); P('|---|---|---|---|---|')
for l in open(f'{B}/results/r104/warm/val.jsonl'):
    r = json.loads(l)
    if r['n'] == 400: P(f"| {r['tag']} | {r['ce_own']:.3f} | {r['ce_other']:.3f} | {r['ce_none']:.3f} | {r['own_lt_other']}/400 |")
rows = [json.loads(l) for f in sorted(glob.glob(f'{B}/{D}/*.jsonl')) for l in open(f)]; Q = [r for r in rows if r['kind'] == 'q']; V = [r for r in rows if r['kind'] == 'video']
ids = [r['id'] for r in Q]; vid = np.array([r['video'] for r in Q]); mins = np.array([r['nC'] / 60 for r in Q]); task = np.array([r['task'] for r in Q])
K = ['base', 'carved_none', 'own', 'other', 'masked_none', 'masked_own', 'masked_other', 'qonly']
RT = {k: np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in Q]) for k in K}
NM = {'base': 'B1 类底座（不划段区）', 'carved_none': '划出段区、不读段', 'own': '新投影层：流中写入、读全部段（本视频）', 'other': '同上，段换成别的视频的',
      'masked_none': '遮掉细节库、不读段', 'masked_own': '遮掉细节库、读本视频的段', 'masked_other': '遮掉细节库、读别的视频的段', 'qonly': '只给问题'}
def boot(d, m):
    vv = sorted(set(vid[m])); ix = {v: np.where((vid == v) & m)[0] for v in vv}; e = d[m].sum()
    bs = [sum(d[ix[vv[k]]].sum() for k in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
GR = [('全部', np.ones(len(Q), bool)), ('视频 ≤ 39 分钟', mins <= 39), ('视频 > 39 分钟', mins > 39)]
P(''); P(f'## 表 2 LVBench {len(set(vid))} 个视频 {len(Q)} 题，热身最终权重：答对数'); P('')
P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())} 题）' for g, m in GR) + ' |'); P('|---|' + '---|' * len(GR))
for k in K: P(f'| {NM[k]} | ' + ' | '.join(f'{RT[k][m].sum():.0f}' for _, m in GR) + ' |')
P(''); P('## 表 3 配对差（题数，95% 按视频自助）'); P('')
P('| 比较 | ' + ' | '.join(g for g, _ in GR) + ' |'); P('|---|' + '---|' * len(GR))
for a, b in (('own', 'base'), ('own', 'other'), ('own', 'carved_none'), ('carved_none', 'base'), ('masked_own', 'qonly'), ('masked_own', 'masked_none'), ('masked_own', 'masked_other'), ('masked_none', 'qonly')):
    P(f'| {NM[a]} − {NM[b]} | ' + ' | '.join(boot(RT[a] - RT[b], m) for _, m in GR) + ' |')
P(''); P('## 表 4 逐题重叠'); P('')
for a, b in (('own', 'base'), ('own', 'other'), ('masked_own', 'masked_other')):
    x, y = RT[a], RT[b]; P(f'- {NM[a]} vs {NM[b]}：都对 {int(((x == 1) & (y == 1)).sum())}，只有前者对 {int(((x == 1) & (y == 0)).sum())}，只有后者对 {int(((x == 0) & (y == 1)).sum())}，都错 {int(((x == 0) & (y == 0)).sum())}')
P(''); P('## 表 5 按题型（答对数）'); P('')
P('| 题型 | 题数 | ' + ' | '.join(NM[k] for k in ('base', 'own', 'other', 'masked_own', 'masked_other', 'qonly')) + ' |'); P('|---|---|' + '---|' * 6)
for t in sorted(set(task)):
    m = task == t; P(f'| {t} | {int(m.sum())} | ' + ' | '.join(f'{RT[k][m].sum():.0f}' for k in ('base', 'own', 'other', 'masked_own', 'masked_other', 'qonly')) + ' |')
P(''); P(f"- 每视频平均秒数：底座流 {np.mean([v['sec']['base'] for v in V]):.0f}，划段区的流 {np.mean([v['sec']['carved'] for v in V]):.0f}；整个视频平均 {np.mean([v['total'] for v in V]):.0f} 秒；显存峰值 {max(v['gb_peak'] for v in V)} GB；GPU {', '.join(sorted(set(v['gpu'] for v in V)))}；预算超出最大值 底座 {max(v['budget']['base'] for v in V)} / 划段区 {max(v['budget']['carved'] for v in V)}；段组数中位 {int(np.median([v['G'] for v in V]))}")
open(f'{B}/results/r104/an104_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
