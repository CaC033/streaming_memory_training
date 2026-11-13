"""ovo-98 analysis: results/r98/v -> results/r98/an98_out.md. Groups as ovo-95/96 (an65 51/24/157; 51 split by the 12 no-read runs;
WeMM first 176/138 from cos_perq tbest_top; evidence position from the raw evidence span / nC). Link to ovo-97: results/r97/lvb."""
import json, glob, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r98'; A94 = f'{B}/analysis_ovo94'
rows, vr = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vr).append(r)
n = len(rows); vid = np.array([r['video'] for r in rows]); ids = [int(r['id']) for r in rows]; gt = np.array([r['gt'] for r in rows])
G65 = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id')
PA = pd.read_csv(f'{A94}/stats_design/perq_all.csv.gz')
NOREAD = [('r84', 'C0'), ('r86', 'c0'), ('r88', 'base'), ('r89', 'base'), ('r89', '1024_none'), ('r89', '512_none'), ('r89', '256_none'), ('r90m1', 'none'), ('r90m8', 'none'), ('r91', 'A_none'), ('r91', 'B_none'), ('r93', 'none')]
PA = PA[[(a, b) in set(NOREAD) for a, b in zip(PA['run'], PA['key'])]].copy(); PA['ok'] = (PA['pred'] == PA['gt']).astype(int); nr = PA.groupby('id').ok.agg(['sum', 'count'])
assert int(nr['count'].min()) == 12
strict = np.array([bool(G65.loc[i, 'strict']) for i in ids]); s12 = np.array([int(nr.loc[i, 'sum']) for i in ids])
COS = pd.read_csv(f'{A94}/answer_in_segment/cos_perq.csv').set_index('qid')['tbest_top']; top = np.array([COS.loc[i] == 1 for i in ids])
pos = np.array([(r['ev'][0] + r['ev'][1]) / 2 / r['nC'] for r in rows])
GR = [('全部', np.ones(n, bool)), ('WeMM 把正确项排第一', top), ('不排第一', ~top), ('全部记住对、有界错', strict),
      ('其中 12 次不读都错', strict & (s12 == 0)), ('其中时对时错', strict & (s12 > 0) & (s12 < 12)), ('其中 12 次都对', strict & (s12 == 12)),
      ('有界对、全部记住错', np.array([bool(G65.loc[i, 'reverse']) for i in ids])), ('两者都对', np.array([bool(G65.loc[i, 'bothright']) for i in ids])),
      ('证据在视频前 1/4', pos < 0.25), ('证据在视频后一半', pos >= 0.5)]
LG = {k: np.array([r['lg'][k] for r in rows]) for k in rows[0]['lg']}
RT = {k: (v.argmax(1) == gt).astype(float) for k, v in LG.items()}
for b in (2, 3): RT[f'N_rand_b{b}'] = np.mean([RT[f'N_rand{s}_b{b}'] for s in range(5)], 0)
L = []; P = L.append
P(f"视频 {len(vr)}，题 {n}；51 题拆分 {int((strict & (s12 == 0)).sum())}/{int((strict & (s12 > 0) & (s12 < 12)).sum())}/{int((strict & (s12 == 12)).sum())}；WeMM 排第一 {int(top.sum())} / 不排第一 {int((~top).sum())}；原始证据定义下无组的题 {sum(1 for r in rows if not r['evg'])}"); P('')
def cnt(k, m): x = RT[k][m]; return f'{x.sum():.0f}（{100 * x.mean():.1f}）' if abs(x.sum() - round(x.sum())) < 1e-9 else f'{x.sum():.1f}（{100 * x.mean():.1f}）'
def table(keys, title):
    P(title); P(''); P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GR) + ' |'); P('|---|' + '---|' * len(GR))
    for k, nm in keys: P(f'| {nm} | ' + ' | '.join(cnt(k, m) for _, m in GR) + ' |')
    P('')
NM = {'N': '新投影层 本视频', 'NX': '新投影层 别的视频（同位置）', 'O': '旧投影层 本视频', 'OX': '旧投影层 别的视频（同位置）'}
K1 = [('none', '不读片段（底座）')] + [(f'{s}_all', f'读全部片段：{NM[s]}') for s in ('N', 'NX', 'O', 'OX')]
for b in (2, 3): K1 += [(f'N_ev_b{b}', f'证据组 +{b}：{NM["N"]}'), (f'NX_ev_b{b}', f'证据组 +{b}：{NM["NX"]}'), (f'N_rand_b{b}', f'随机非证据组 +{b}：{NM["N"]}（5 次平均）'), (f'O_ev_b{b}', f'证据组 +{b}：{NM["O"]}')]
table(K1, '## 表 1 完整系统（细节库与最近窗口都在）：答对数（正确率 %）')
K2 = [('mask_qonly_prefixpos', '只给问题（问题紧接提示）')] + [(f'mask_L2_{s}', f'提示后直接算的片段 K/V：{NM[s]}') for s in NM] + [('mask_qonly_streampos', '只给问题（问题在流末位置）')]
K2 += [(f'mask_L3_{s}', f'流里旁路写入，不合并：{NM[s]}') for s in NM] + [(f'mask_L4_{s}', f'合并后，含证据块的组：{NM[s]}') for s in NM] + [(f'mask_L4r_{s}', f'合并后，按原始证据时间段取组：{NM[s]}') for s in NM]
table(K2, '## 表 2 遮掉细节库与最近窗口，只读证据部分：答对数（正确率 %）')
rng = np.random.default_rng(98)
def boot(d, mask):
    vv = sorted(set(vid[mask])); ix = {v: np.where((vid == v) & mask)[0] for v in vv}; e = d[mask].sum()
    bs = [sum(d[ix[vv[j]]].sum() for j in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.1f} [{lo:+.1f}, {hi:+.1f}]'
GP = [GR[0], GR[1], GR[2], GR[3], GR[4], GR[9], GR[10]]
PR = [('N_all', 'none'), ('N_all', 'NX_all'), ('N_all', 'O_all'), ('O_all', 'none'), ('O_all', 'OX_all'), ('NX_all', 'none')]
for b in (2, 3): PR += [(f'N_ev_b{b}', f'NX_ev_b{b}'), (f'N_ev_b{b}', f'N_rand_b{b}'), (f'N_ev_b{b}', 'N_all'), (f'N_ev_b{b}', 'none'), (f'N_ev_b{b}', f'O_ev_b{b}')]
PR += [('mask_L2_N', 'mask_L2_O'), ('mask_L2_N', 'mask_L2_NX'), ('mask_L2_N', 'mask_qonly_prefixpos'), ('mask_L3_N', 'mask_L2_N'), ('mask_L3_N', 'mask_L3_NX'), ('mask_L3_N', 'mask_L3_O'),
       ('mask_L4_N', 'mask_L3_N'), ('mask_L4_N', 'mask_L4_NX'), ('mask_L4_N', 'mask_L4_O'), ('mask_L4_N', 'mask_qonly_streampos'), ('mask_L4r_N', 'mask_L4r_NX'), ('mask_L4r_N', 'mask_L4r_O'),
       ('mask_L3_O', 'mask_L2_O'), ('mask_L4_O', 'mask_L3_O')]
P('## 表 3 同作业配对差（题数，95% 视频自助 10,000 次；随机组为 5 次平均）'); P('')
P('| 比较 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GP) + ' |'); P('|---|' + '---|' * len(GP))
for a, b in PR: P(f'| {a} − {b} | ' + ' | '.join(boot(RT[a] - RT[b], m) for _, m in GP) + ' |')
P('')
def debias(k, ref):
    c = lambda X: X - X.mean(1, keepdims=True); d = c(LG[k]) - c(LG[ref]); out = LG[k].copy().astype(float)
    for v_ in set(vid): m = vid == v_; out[m] = LG[k][m] - d[~m].mean(0)
    return (out.argmax(1) == gt).astype(float)
P('## 表 4 留一视频去掉平均字母偏移后的答对数（完整系统读法对\"不读片段\"，遮掉读法对同位置的\"只给问题\"）'); P('')
P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GP) + ' |'); P('|---|' + '---|' * len(GP))
for k in ['N_all', 'NX_all', 'O_all', 'OX_all', 'N_ev_b2', 'NX_ev_b2', 'N_ev_b3', 'NX_ev_b3', 'O_ev_b2']:
    x = debias(k, 'none'); P(f'| {k}（参照 none {int(RT["none"].sum())}） | ' + ' | '.join(f'{x[m].sum():.0f}' for _, m in GP) + ' |')
for k in [f'mask_L2_{s}' for s in NM]:
    x = debias(k, 'mask_qonly_prefixpos'); P(f'| {k}（参照 mask_qonly_prefixpos {int(RT["mask_qonly_prefixpos"].sum())}） | ' + ' | '.join(f'{x[m].sum():.0f}' for _, m in GP) + ' |')
for k in [f'mask_{lv}_{s}' for lv in ('L3', 'L4') for s in NM]:
    x = debias(k, 'mask_qonly_streampos'); P(f'| {k}（参照 mask_qonly_streampos {int(RT["mask_qonly_streampos"].sum())}） | ' + ' | '.join(f'{x[m].sum():.0f}' for _, m in GP) + ' |')
P('')
R97 = {}
for f in glob.glob(f'{B}/results/r97/lvb/*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['kind'] == 'q': R97[int(r['id'])] = r
P('## 表 5 与 ovo-97 逐题对照（遮掉设置，提示后直接算的片段 K/V）'); P('')
P('| 本作业 | ovo-97 | 两边答对数 | 逐题答案一致 | logit 最大绝对差 |'); P('|---|---|---|---|---|')
for a, b in (('mask_L2_N', 'kvonly_new_own'), ('mask_L2_NX', 'kvonly_new_oth'), ('mask_L2_O', 'kvonly_old_own'), ('mask_L2_OX', 'kvonly_old_oth'), ('mask_qonly_prefixpos', 'qonly')):
    Y = np.array([R97[i]['lg'][b] for i in ids]); y = int(sum(np.argmax(Y[j]) == gt[j] for j in range(n)))
    P(f'| {a} | {b} | {int(RT[a].sum())} / {y} | {int((LG[a].argmax(1) == Y.argmax(1)).sum())}/{n} | {np.abs(LG[a] - Y).max():.4f} |')
P(''); I = [v['info'] for v in vr]
P(f"- 预算：逐块'流+片段−底座'最大值 {max(x['budget']['over_base_max'] for x in I)}；平均组数 {np.mean([x['G'] for x in I]):.1f}；合并总数 {sum(x['merges'] for x in I)}；平均证据组（原始时间段 / ovo-83 时间段）{np.mean([len(r['evg']) for r in rows]):.2f} / {np.mean([len(r['g85']) for r in rows]):.2f}；平均证据块 {np.mean([len(r['evt']) for r in rows]):.2f}")
P(f"- GPU 计时合计 {sum(sum(v['sec'].values()) for v in vr) / 3600:.2f} 小时；" + ', '.join(sorted(set(v['gpu'] for v in vr))))
open(f'{D}/an98_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
