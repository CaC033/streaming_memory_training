"""ovo-99 stage 2 analysis: training log (results/r99/train/log.jsonl) and held-out long_train evaluation (results/r99/heldeval).
-> results/r99/an99e_out.md"""
import json, glob, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r99'
L = []; P = L.append; rng = np.random.default_rng(99)
LOG0 = [json.loads(l) for l in open(f'{D}/train/log.jsonl')]; LOG = sorted({x['step']: x for x in LOG0}.values(), key=lambda x: x['step'])   # steps redone after a resume: keep the last record
P(f"## 表 0 训练记录（每 10 步平均；训练流上：不读片段 / 读片段 的隐藏距离与答对数）"); P('')
P('| 步 | 预算 | 隐藏距离 不读 → 读 | 选项 KL 不读 → 读 | 答对 不读 / 读 / 教师（每步 20 题，平均） | 梯度范数 | 每步秒数 |'); P('|---|---|---|---|---|---|---|')
for i in range(0, len(LOG), 10):
    w = LOG[i:i + 10]; f = lambda k: np.mean([x[k] for x in w])
    P(f"| {w[0]['step']}–{w[-1]['step']} | {'/'.join(str(b) for b in sorted({x['bud'] for x in w}))} | {f('hd0'):.4f} → {f('hd'):.4f} | {f('kl0'):.4f} → {f('kl'):.4f} | {f('right0'):.1f} / {f('right'):.1f} / {f('right_t'):.1f} | {f('gn'):.3f} | {f('total'):.0f} |")
P(f"- 训练 {len(LOG)} 步（日志共 {len(LOG0)} 行，续跑后重做的步只留最后一次），流 {len({x['stream'] for x in LOG})} 条；按步计时合计 {sum(x['total'] for x in LOG0) / 3600:.2f} 小时（含重做的步）"); P('')
J = [json.load(open(f)) for f in sorted(glob.glob(f'{D}/heldeval/*.json'))]
gt = np.array([g for j in J for g in j['gt']]); sid = np.array([j['stream'] for j in J for _ in j['gt']]); role = np.array([r for j in J for r in j['role']]); typ = np.array([t[0] for j in J for t in j['type']])
n = len(gt); KS = ['none', 'N', 'NX', 'I']
RT = {k: np.array([float(np.argmax(x) == g) for j in J for x, g in zip(j['res'][k]['lg'], j['gt'])]) for k in KS}
RT['teacher'] = np.array([float(np.argmax(x) == g) for j in J for x, g in zip(j['teacher'], j['gt'])])
AG = {k: np.array([float(np.argmax(x) == np.argmax(t)) for j in J for x, t in zip(j['res'][k]['lg'], j['teacher'])]) for k in KS}
HD = {k: np.array([h for j in J for h in j['res'][k]['hd']]) for k in KS}; KLd = {k: np.array([h for j in J for h in j['res'][k]['kl']]) for k in KS}
NM = {'teacher': '教师（全部 KV）', 'none': '不读片段', 'N': '读片段：训练后，本流', 'NX': '读片段：训练后，别的流（同位置）', 'I': '读片段：训练前（ovo-97 投影层），本流'}
GR = [('全部', np.ones(n, bool)), ('流自己的证据题', role == 'evidence'), ('填充片段的题', role == 'filler')] + [(f'题型 {t}', typ == t) for t in sorted(set(typ))]
P(f'## 表 1 留出长训练流（{len(J)} 条，{n} 题，细节预算 8,192）：答对数（正确率 %）与相对教师的距离'); P('')
P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GR) + ' | 隐藏距离 | 选项 KL | 与教师答案一致 |'); P('|---|' + '---|' * (len(GR) + 3))
for k in ['teacher'] + KS:
    P(f'| {NM[k]} | ' + ' | '.join(f'{RT[k][m].sum():.0f}（{100 * RT[k][m].mean():.1f}）' for _, m in GR) + (f' | {HD[k].mean():.4f} | {KLd[k].mean():.4f} | {AG[k].mean():.3f} |' if k in KS else ' | — | — | — |'))
P('')
def boot(d, m):
    vv = sorted(set(sid[m])); ix = {v: np.where((sid == v) & m)[0] for v in vv}; e = d[m].sum()
    bs = [sum(d[ix[vv[k]]].sum() for k in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
def bootm(d):
    vv = sorted(set(sid)); ix = {v: np.where(sid == v)[0] for v in vv}; e = d.mean()
    bs = [np.concatenate([d[ix[vv[k]]] for k in rng.integers(0, len(vv), len(vv))]).mean() for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.4f} [{lo:+.4f}, {hi:+.4f}]'
P('## 表 2 配对差（答对题数与隐藏距离，95% 按流自助 10,000 次）'); P('')
P('| 比较 | ' + ' | '.join(g for g, _ in GR) + ' | 隐藏距离差 |'); P('|---|' + '---|' * (len(GR) + 1))
for a, b in (('N', 'none'), ('N', 'NX'), ('N', 'I'), ('I', 'none'), ('NX', 'none')):
    P(f'| {NM[a]} − {NM[b]} | ' + ' | '.join(boot(RT[a] - RT[b], m) for _, m in GR) + f' | {bootm(HD[a] - HD[b])} |')
P(''); P(f"- 预算：逐块'流+片段−底座'最大值 {max(j['budget']['over_base_max'] for j in J)}；GPU 计时合计 {sum(j['total'] for j in J) / 3600:.2f} 小时；{', '.join(sorted(set(j['gpu'] for j in J)))}")
open(f'{D}/an99e_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
