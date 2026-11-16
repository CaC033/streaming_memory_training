"""ovo-132 summary table: results/r132/probe_<tag>.json (tags n2000, n10000, n0 = all usable sentences, n0_vm = all + 2,016 VideoMarathon
questions) and the ovo-131 reference rows (results/r131/probe.json). Prints the table that the report copies; writes results/r132/an132_out.md."""
import json, os, sys
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r132'
TAGS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['n2000', 'n10000', 'n0', 'n0_vm']
P = {t: json.load(open(f'{R}/probe_{t}.json')) for t in TAGS if os.path.exists(f'{R}/probe_{t}.json')}
R131 = {r['name']: r for r in json.load(open(f'{B}/results/r131/probe.json'))['rows']}
f = lambda d: f"{d['top1']:.3f} / {d['top3']:.3f}"
def lab(t, o):
    n = o['n']['fit']; return f"{o['n']['fit'] - o.get('n_vm_fit', 0):,} 句" + (f" + {o['n_vm_fit']:,} 道 VideoMarathon 题" if o.get('n_vm_fit') else '')
L = ['| 打分器 | 训练数据 | 学习率 / 权重衰减 / 轮数 | 拟合用 前1 | 留出视频的句子 前1 | Vript 验证 前1 / 前3 | VideoMarathon 验证 前1 / 前3 | LVBench 合并 51 组 前1 / 前3 |', '|---|---|---|---|---|---|---|---|']
hp = lambda h: '–' if not h else f"{h['lr']} / {h['wd']} / {h['epochs']}"
for key in ('P1 查询侧满秩映射，键不动', 'P2 两侧都可学（平均键）', 'P3 WeMM 双线性', 'P0 只用位置'):
    for t, o in P.items():
        for r in o['rows']:
            if r['name'] == key: L.append(f"| {key} | {lab(t, o)} | {hp(r['hp'])} | {r['fit']['top1']:.3f} | {r['sel']['top1']:.3f} | {f(r['vval'])} | {f(r['val'])} | {f(r['lvb'])} |")
o0 = next(iter(P.values()))
for key in ('P1 冻结的查询（W = 0，不训练）', 'WeMM 余弦（不训练）'):
    r = next(r for r in o0['rows'] if r['name'] == key); L.append(f"| {key} | – | – | – | {r['sel']['top1']:.3f} | {f(r['vval'])} | {f(r['val'])} | {f(r['lvb'])} |")
for nm, short in (('P1 查询侧满秩映射，键不动：6 层相加，组内取平均', 'ovo-131 P1'), ('P2 两侧都可学：6 层相加，组的平均键（512 维）', 'ovo-131 P2 平均键'), ('P3 不经过 Qwen：WeMM 问题向量 × 组的 WeMM 向量，训练的双线性', 'ovo-131 P3'), ('P0 只用位置（不看问题也不看键）', 'ovo-131 P0 只看位置'), ('P3 WeMM 余弦（不训练）', 'ovo-131 WeMM 余弦'), ('P1 冻结的查询（W = 0，不训练），6 层相加，组内取平均', 'ovo-131 冻结查询')):
    r = R131[nm]; L.append(f"| {short}（参照，抄自 results/r131/probe_out.md） | 2,016 道 VideoMarathon 题 | {hp(r['hp'])} | {r['fit']['top1']:.3f} | – | – | {f(r['val'])} | {f(r['lvb'])} |")
r = o0['rows'][0]; L.append(f"| 随机排序时的前 1 命中率；题数 | – | – | – | {r['sel']['chance']:.3f}；{r['sel']['n']} | {r['vval']['chance']:.3f}；{r['vval']['n']} | {r['val']['chance']:.3f}；{r['val']['n']} | {r['lvb']['chance']:.3f}；{r['lvb']['n']} |")
L.append('')
L.append('| 作业标签 | GPU | 作业号 | 秒 | 查询特征秒 | 查询重建差 | 显存峰值 GB | 题数 |')
L.append('|---|---|---|---|---|---|---|---|')
for t, o in P.items(): L.append(f"| {t} | {o['gpu']} | {o['job']} | {o['sec_total']} | {o['sec_query_features']} | {o['reconstruction_check_max_prob_diff']:.4f} | {o.get('gb_peak')} | {json.dumps(o['n'])} |")
L.append(''); L.append('数据：' + json.dumps(o0['vript'], ensure_ascii=False) + '；Vript 验证：' + json.dumps(o0['vript_val'], ensure_ascii=False))
# identity with ovo-131 for untrained scorers on VideoMarathon val / LVBench
for key, nm in (('P1 冻结的查询（W = 0，不训练）', 'P1 冻结的查询（W = 0，不训练），6 层相加，组内取平均'), ('WeMM 余弦（不训练）', 'P3 WeMM 余弦（不训练）')):
    r = next(r for r in o0['rows'] if r['name'] == key); L.append(f"与 ovo-131 同一未训练打分器（{key}）：验证 {r['val']['top1']} vs {R131[nm]['val']['top1']}，LVBench {r['lvb']['top1']} vs {R131[nm]['lvb']['top1']}")
open(f'{R}/an132_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
