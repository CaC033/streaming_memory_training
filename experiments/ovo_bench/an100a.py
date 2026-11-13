"""ovo-100 stage 1: Qwen3.5-2B base on LVBench 314 (results/r100/s1lvb) and long_train held-out headroom (results/r100/cache).
-> results/r100/an100a_out.md"""
import json, glob, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r100'
L = []; P = L.append; rng = np.random.default_rng(100)
rows, vr = [], []
for f in sorted(glob.glob(f'{D}/s1lvb/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vr).append(r)
n = len(rows); vid = np.array([r['video'] for r in rows]); ids = [int(r['id']) for r in rows]; gt = np.array([r['gt'] for r in rows])
RT = {k: np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in rows]) for k in rows[0]['lg']}
G65 = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id')
mins = np.array([r['nC'] / 60 for r in rows])
GR = [('全部', np.ones(n, bool)), ('9B 上全部记住对、有界错', np.array([bool(G65.loc[i, 'strict']) for i in ids])), ('9B 上有界对、全部记住错', np.array([bool(G65.loc[i, 'reverse']) for i in ids])),
      ('9B 上两者都对', np.array([bool(G65.loc[i, 'bothright']) for i in ids])), ('视频 < 60 分钟', mins < 60), ('视频 ≥ 60 分钟', mins >= 60)]
NM = {'full': '全部 KV', 'perhead': '每头保留，6 个全注意力层都存（8,192/层）', 'b1': 'B1 类：前 3 个全注意力层存长期细节（预算移到这里），后 3 层只留前缀和最近窗口', 'qonly': '只给问题'}
def boot(d, m, sid):
    vv = sorted(set(sid[m])); ix = {v: np.where((sid == v) & m)[0] for v in vv}; e = d[m].sum()
    bs = [sum(d[ix[vv[k]]].sum() for k in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
P(f'## 表 1 Qwen3.5-2B，LVBench（{len(vr)} 个视频，{n} 题），不读片段：答对数（正确率 %）'); P('')
P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GR) + ' |'); P('|---|' + '---|' * len(GR))
for k in ('full', 'perhead', 'b1', 'qonly'): P(f'| {NM[k]} | ' + ' | '.join(f'{RT[k][m].sum():.0f}（{100 * RT[k][m].mean():.1f}）' for _, m in GR) + ' |')
P('')
P('## 表 2 配对差（题数，95% 视频自助 10,000 次）'); P('')
P('| 比较 | ' + ' | '.join(g for g, _ in GR) + ' |'); P('|---|' + '---|' * len(GR))
for a, b in (('full', 'perhead'), ('full', 'b1'), ('b1', 'perhead'), ('perhead', 'qonly'), ('b1', 'qonly')): P(f'| {NM[a]} − {NM[b]} | ' + ' | '.join(boot(RT[a] - RT[b], m, vid) for _, m in GR) + ' |')
P('')
best = 'b1' if RT['b1'].sum() >= RT['perhead'].sum() else 'perhead'; gap = RT['full'].sum() - RT[best].sum()
P(f"- 较好的有界底座：{NM[best]}（{RT[best].sum():.0f}）；全部 KV − 较好底座 = {gap:+.0f} 题 → " + ('≥ 10，继续' if gap >= 10 else '< 10，停止'))
P(f"- 每视频平均秒数：" + ', '.join(f"{k} {np.mean([v['sec'][k] for v in vr]):.0f}" for k in vr[0]['sec']) + f"；显存峰值 {max(v['gb_peak'] for v in vr)} GB；{', '.join(sorted(set(v['gpu'] for v in vr)))}；预算超出最大值 " + str(max(x['budget']['over_base_max'] for v in vr for x in v['info'].values())))
P('')
J = [json.load(open(f)) for f in sorted(glob.glob(f'{D}/cache/*.json')) if '_' not in f.split('/')[-1]]; J = [j for j in J if j['split'] == 'heldout']
if J:
    gl = np.array([g for j in J for g in j['gt']]); sid = np.array([j['stream'] for j in J for _ in j['gt']]); role = np.array([r for j in J for r in j['role']]); m_ = len(gl)
    K = ['teacher'] + sorted(k for k in J[0]['res'] if k != 'teacher')
    RL = {k: np.array([float(np.argmax(x) == g) for j in J for x, g in zip((j['res'][k] if k == 'teacher' else j['res'][k]['lg']), j['gt'])]) for k in K}
    GL = [('全部', np.ones(m_, bool)), ('流自己的证据题', role == 'evidence'), ('填充片段的题', role == 'filler')]
    P(f'## 表 3 长训练流留出 {len(J)} 条（{m_} 题），Qwen3.5-2B：答对数（正确率 %）'); P('')
    P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GL) + ' | 教师 − 该读法（95% 按流自助） | 隐藏距离 | 选项 KL |'); P('|---|' + '---|' * (len(GL) + 3))
    for k in K:
        nm = '教师：全部 KV' if k == 'teacher' else f"有界不读：{NM[k.split('_b')[0]].split('，')[0].split('：')[0]}，细节预算 {k.split('_b')[1]}"
        ex = (' | — | — | — |' if k == 'teacher' else f" | {boot(RL['teacher'] - RL[k], np.ones(m_, bool), sid)} | {np.mean([h for j in J for h in j['res'][k]['hd']]):.4f} | {np.mean([h for j in J for h in j['res'][k]['kl']]):.4f} |")
        P(f'| {nm} | ' + ' | '.join(f'{RL[k][m].sum():.0f}（{100 * RL[k][m].mean():.1f}）' for _, m in GL) + ex)
    P('')
    for k in K[1:]:
        g8 = RL['teacher'].sum() - RL[k].sum(); P(f"- {k}：教师 − 有界 = {g8:+.0f} 题 / {m_}（每 400 题 {400 * g8 / m_:.1f}）" + ('；≥ 15，按 8K 训练' if 400 * g8 / m_ >= 15 else '；< 15，训练用 2K/4K/8K 混合预算'))
    P(f"- 每条流平均秒数：" + ', '.join(f"{k} {np.mean([j['sec'].get(k, 0) for j in J]):.0f}" for k in J[0]['sec']) + f"；{', '.join(sorted(set(j['gpu'] for j in J)))}")
open(f'{D}/an100a_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
