"""ovo-99 stage 1 (headroom gate): held-out long_train streams, full-KV teacher vs bounded B1 no-read at each detail budget.
results/r99/cache/<stream>.json -> results/r99/an99a_out.md"""
import json, glob, numpy as np, sys
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r99'
DATA = {o['stream']: o for o in json.load(open(f'{D}/data.json'))}
J = [json.load(open(f)) for f in sorted(glob.glob(f'{D}/cache/*.json')) if '_' not in f.split('/')[-1]]; J = [j for j in J if j['split'] == 'heldout' and 'res' in j]
for j in J:
    for f in glob.glob(f"{D}/cache/{j['stream']}_*.json"):
        x = json.load(open(f)); j['res'].update({k: v for k, v in x['res'].items() if k.startswith('b')}); j['sec'].update({k: v for k, v in x['sec'].items() if k.startswith('stream')})
BUD = sorted({int(k[1:]) for j in J for k in j['res'] if k.startswith('b')})
J = [j for j in J if all(f'b{b}' in j['res'] for b in BUD)]
gt = np.array([g for j in J for g in j['gt']]); sid = np.array([j['stream'] for j in J for _ in j['gt']]); role = np.array([r for j in J for r in j['role']])
dend = np.array([d for j in J for d in j['dist_end']]); typ = np.array([t[0] for j in J for t in j['type']])
RT = {'teacher': np.array([float(np.argmax(x) == g) for j in J for x, g in zip(j['res']['teacher'], j['gt'])])}
for b in BUD: RT[f'b{b}'] = np.array([float(np.argmax(x) == g) for j in J for x, g in zip(j['res'][f'b{b}']['lg'], j['gt'])])
HD = {b: np.array([h for j in J for h in j['res'][f'b{b}']['hd']]) for b in BUD}; KL = {b: np.array([h for j in J for h in j['res'][f'b{b}']['kl']]) for b in BUD}
AG = {b: np.array([float(np.argmax(x) == np.argmax(t)) for j in J for x, t in zip(j['res'][f'b{b}']['lg'], j['res']['teacher'])]) for b in BUD}
n = len(gt); L = []; P = L.append; rng = np.random.default_rng(99)
def boot(d, m):
    vv = sorted(set(sid[m])); ix = {v: np.where((sid == v) & m)[0] for v in vv}; e = d[m].sum()
    bs = [sum(d[ix[vv[k]]].sum() for k in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
GR = [('全部', np.ones(n, bool)), ('流自己的证据题', role == 'evidence'), ('填充片段的题', role == 'filler'), ('距流末 > 40 分钟', dend > 2400), ('距流末 20–40 分钟', (dend > 1200) & (dend <= 2400))] + [(f'题型 {t}', typ == t) for t in sorted(set(typ))]
lens = [DATA[j['stream']]['nC'] / 60 for j in J]
P(f"留出流 {len(J)} 条，题 {n}；流长（分钟）最短 {min(lens):.1f}、中位 {np.median(lens):.1f}、最长 {max(lens):.1f}；题到流末的距离（分钟）中位 {np.median(dend) / 60:.1f}"); P('')
P('## 表 1 教师（全 KV）与有界不读：答对数（正确率 %）'); P('')
P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GR) + ' |'); P('|---|' + '---|' * len(GR))
for k, nm in [('teacher', '教师：全部 KV')] + [(f'b{b}', f'有界不读：细节预算 {b}') for b in BUD]:
    P(f'| {nm} | ' + ' | '.join(f'{RT[k][m].sum():.0f}（{100 * RT[k][m].mean():.1f}）' for _, m in GR) + ' |')
P('')
P('## 表 2 教师 − 有界（题数，95% 按流自助 10,000 次）与有界相对教师的距离'); P('')
P('| 细节预算 | ' + ' | '.join(f'{g}' for g, _ in GR) + ' | 隐藏距离 | 选项 KL | 与教师答案一致 |'); P('|---|' + '---|' * (len(GR) + 3))
for b in BUD: P(f'| {b} | ' + ' | '.join(boot(RT['teacher'] - RT[f'b{b}'], m) for _, m in GR) + f' | {HD[b].mean():.4f} | {KL[b].mean():.4f} | {AG[b].mean():.3f} |')
P('')
for b in BUD:
    tw = int(((RT['teacher'] == 1) & (RT[f'b{b}'] == 0)).sum()); bw = int(((RT['teacher'] == 0) & (RT[f'b{b}'] == 1)).sum())
    P(f'- 预算 {b}：教师对、有界错 {tw} 题；教师错、有界对 {bw} 题；差 {tw - bw}（每 400 题 {400 * (tw - bw) / n:.1f}）')
g8 = (RT['teacher'] - RT['b8192']).sum() if 8192 in BUD else None
g2 = (RT['teacher'] - RT['b2048']).sum() if 2048 in BUD else None
if g2 is not None: P(f"- 2K 下 教师 − 有界 = {g2:.0f} 题 / {n}（每 400 题 {400 * g2 / n:.1f}）；" + ('< 10 / 400：停止' if 400 * g2 / n < 10 else '≥ 10 / 400：按 2K/4K/8K 混合预算训练、8K 评估'))
if g8 is not None:
    P(f"- 门槛：8K 下 教师 − 有界 = {g8:.0f} 题 / {n} 题（每 400 题 {400 * g8 / n:.1f}，{100 * g8 / n:.1f}%）；" + ('≥ 15 / 400 或 ≥ 7.5%，按 8K 训练' if (400 * g8 / n >= 15 or 100 * g8 / n >= 7.5) else '< 15 / 400，需测 2K / 4K'))
I = [j['sec'] for j in J]; P(f"- 每条流平均秒数：" + ', '.join(f"{k} {np.mean([x.get(k, 0) for x in I]):.0f}" for k in sorted({k for x in I for k in x})) + f"；GPU {', '.join(sorted(set(j['gpu'] for j in J)))}；显存峰值 {max(j['gb_peak'] for j in J)} GB")
open(f'{D}/an99a_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
