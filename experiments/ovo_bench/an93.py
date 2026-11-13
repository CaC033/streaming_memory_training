"""ovo-93 analysis: results/r93/v -> results/r93/an93_out.md"""
import json, glob, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r93'
rows, vr = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vr).append(r)
G65 = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id'); n = len(rows); vid = np.array([r['video'] for r in rows]); ids = [r['id'] for r in rows]
GR = {'全部': np.ones(n, bool), '全部记住对、有界错': np.array([bool(G65.loc[i, 'strict']) for i in ids]), '有界对、全部记住错': np.array([bool(G65.loc[i, 'reverse']) for i in ids]), '两者都对': np.array([bool(G65.loc[i, 'bothright']) for i in ids])}
NM = {'none': '不读片段', 'r1': '1 计数和最小的相邻一对按计数平均 + log(计数) 偏置', 'r2': '2 同 1 的合并，不加偏置', 'r3': '3 计数和最小的相邻一对只留较新段的原始 KV（不加偏置）',
      'r4': '4 不合并，丢最老的段', 'r5': '5 不合并、不设上限（全部段，参考）', 'r6': '6 V 相似度最高的相邻一对按计数平均，不加偏置', 'r7': '7 V 相似度最高的相邻一对只留较新段的原始 KV', 'r1w': '1 但按 WeMM 相似度选相邻对（ovo-91 写法）'}
SK = {'r1': 'r1', 'r2': 'r1', 'r3': 'r3', 'r4': 'r4', 'r5': 'r5', 'r6': 'r6', 'r7': 'r7', 'r1w': 'r1w'}
RT = {k: np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in rows]) for k in NM}
BYTES = lambda e: e * 8 * 4 * 256 * 2 * 2      # entries per layer x 8 layers x 4 KV heads x 256 dims x (K, V) x bf16
I = [v['info'] for v in vr]
L = []; P = L.append
P(f'## 表 1 答对数（正确率 %），{len(vr)} 个视频 / {n} 题；合并或丢弃次数与片段区大小为各视频之和 / 平均'); P('')
P('| 合并规则 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GR.items()) + ' | 合并次数（总） | 丢弃次数（总） | 结束时每层片段条目（平均 / 最大） | 片段区字节（平均，MB） |'); P('|---|' + '---|' * (len(GR) + 4))
for k, nm in NM.items():
    cells = [f'{int(RT[k][m].sum())}（{100 * RT[k][m].mean():.1f}）' for m in GR.values()]
    if k == 'none': extra = ['—', '—', '0 / 0', '0']
    else:
        S = [x['sec'][SK[k]] for x in I]; e = [s['entries_end'] for s in S]
        extra = [str(sum(s['merges'] for s in S)), str(sum(s['drops'] for s in S)), f'{np.mean(e):.0f} / {max(e)}', f'{BYTES(np.mean(e)) / 2 ** 20:.1f}']
    P(f'| {nm} | ' + ' | '.join(cells + extra) + ' |')
e5 = [x['sec']['r5']['entries_end'] for x in I]; ec = [x['carve_entries_end'] for x in I]
P(''); P(f"- 切出量：每层 {np.mean(ec):.0f} 条（{BYTES(np.mean(ec)) / 2 ** 20:.1f} MB）；规则 5 多用 {np.mean(e5) - np.mean(ec):.0f} 条/层，即 {BYTES(np.mean(e5) - np.mean(ec)) / 2 ** 20:.1f} MB（平均），流本身平均 {np.mean([x['stream_entries_end'] for x in I]):.0f} 条（8 层合计），规则 5 片段区占流的 {np.mean([8 * a / x['stream_entries_end'] for a, x in zip(e5, I)]):.3f} 倍")
P('- 规则 6 / 7：V 相似度选出的相邻对与"计数和最小"的相邻对相同的比例 ' + ' / '.join(f"{sum(x['sec'][k]['same_as_min'] for x in I)}/{sum(x['sec'][k]['n_vsim'] for x in I)}" for k in ('r6', 'r7')))
P(f"- 预算：逐块'流+片段−底座'最大值 {max(x['budget']['over_base_max'] for x in I)}；规则 1–4 和 1w 片段条目超过切出量的次数 {sum(v['smoke_checks']['entries_over_carve_events'] for v in vr)}")
rng = np.random.default_rng(93)
def boot(d, mask):
    vv = sorted(set(vid[mask])); ix = {v: np.where((vid == v) & mask)[0] for v in vv}; e = d[mask].sum()
    bs = [sum(d[ix[vv[j]]].sum() for j in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]（{int((d[mask] > 0).sum())}·{int((d[mask] < 0).sum())}）'
P(''); P('## 表 2 同作业配对差（题数，95% 视频自助；括号内 只前者对·只后者对）'); P('')
P('| 比较 | ' + ' | '.join(GR) + ' |'); P('|---|' + '---|' * len(GR))
for ref in ('none', 'r1'):
    for k in NM:
        if k in ('none', ref): continue
        P(f'| {NM[k]} − {NM[ref]} | ' + ' | '.join(boot(RT[k] - RT[ref], m) for m in GR.values()) + ' |')
P(''); P(f"- GPU 计时合计 {sum(sum(v['sec'].values()) for v in vr) / 3600:.2f} 小时；" + ', '.join(sorted(set(v['gpu'] for v in vr))))
open(f'{D}/an93_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
