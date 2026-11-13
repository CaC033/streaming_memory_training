"""ovo-90 LVBench analysis (eval only): results/r90/lvb_m{8,1}/v -> results/r90/an90e_out.md"""
import json, glob, os, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
G65 = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id'); rng = np.random.default_rng(90)
NM = {'none': '不读片段（细节库已切出）', 'own': '训练后的片段', 'other': '训练后、别的视频的片段', 'untrained': '未训练的 ovo-85 投影层（同样的隔离+旋转写法）'}
L = []; P = L.append
def boot(d, mask, vid):
    vv = sorted(set(vid[mask])); ix = {v: np.where((vid == v) & mask)[0] for v in vv}; e = d[mask].sum()
    bs = [sum(d[ix[vv[j]]].sum() for j in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
for m in (8, 1):
    D = f'{B}/results/r90/lvb_m{m}/v'
    rows, vr = [], []
    for f in sorted(glob.glob(f'{D}/*.jsonl')):
        for l in open(f):
            r = json.loads(l); (rows if r['kind'] == 'q' else vr).append(r)
    if not rows: continue
    n = len(rows); vid = np.array([r['video'] for r in rows]); ids = [r['id'] for r in rows]
    GR = {'全部': np.ones(n, bool), '全部记住对、有界错': np.array([bool(G65.loc[i, 'strict']) for i in ids]), '有界对、全部记住错': np.array([bool(G65.loc[i, 'reverse']) for i in ids]), '两者都对': np.array([bool(G65.loc[i, 'bothright']) for i in ids])}
    RT = {k: np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in rows]) for k in NM}
    P(f'## m={m}：{len(vr)} 个视频，{n} 题；每格：答对 / 与对照的配对差 [95% 视频自助] / 只它对·只对照对'); P('')
    for ref in ('none', 'other'):
        P(f'对照 = {NM[ref]}：'); P('')
        P('| 读法 | ' + ' | '.join(f'{g}（{int(mm.sum())} 题）' for g, mm in GR.items()) + ' |'); P('|---|' + '---|' * len(GR))
        for k in NM:
            cells = []
            for g, mm in GR.items():
                d = RT[k] - RT[ref]; cells.append(f"{int(RT[k][mm].sum())} / {'—' if k == ref else boot(d, mm, vid)} / {int((d[mm] > 0).sum())}·{int((d[mm] < 0).sum())}")
            P(f'| {NM[k]} | ' + ' | '.join(cells) + ' |')
        P('')
    I = [v['info'] for v in vr]
    P(f"- 片段：每视频块数 {np.mean([x['ntiles'] for x in I]):.1f}，合并后组数 {np.mean([x['groups_own'] for x in I]):.1f}，结束时每层片段条目 {np.mean([x['seg_entries_end'] for x in I]):.0f}；逐块'流+片段−底座'最大值 {max(x['budget']['over_base_max'] for x in I)}；每层偏置 {I[0]['bias']}")
    P(f"- GPU 计时合计 {sum(sum(v['sec'].values()) for v in vr) / 3600:.2f} 小时；" + ', '.join(sorted(set(v['gpu'] for v in vr)))); P('')
open(f'{B}/results/r90/an90e_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
