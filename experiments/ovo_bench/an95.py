"""ovo-95 analysis: results/r95/v -> results/r95/an95_out.md. Groups: an65 (51 / 24 / 157); the 51 split by the 12 no-segment-read runs
in analysis_ovo94/stats_design/perq_all.csv.gz (always wrong / swing / always right); 176 / 138 = analysis_ovo94/answer_in_segment/cos_perq.csv
tbest_top (WeMM's evidence-overlap tile ranks the correct option first); evidence-clip-only reference = memory_splice/results/lvb_evonly
(ms-38; 1 fps 320x240 and 2 fps 448x336, question only), available for part of the 314."""
import json, glob, ast, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r95'; A94 = f'{B}/analysis_ovo94'
rows, vr = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vr).append(r)
n = len(rows); vid = np.array([r['video'] for r in rows]); ids = [int(r['id']) for r in rows]; gt = np.array([r['gt'] for r in rows])
G65 = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id')
PA = pd.read_csv(f'{A94}/stats_design/perq_all.csv.gz')
NOREAD = [('r84', 'C0'), ('r86', 'c0'), ('r88', 'base'), ('r89', 'base'), ('r89', '1024_none'), ('r89', '512_none'), ('r89', '256_none'), ('r90m1', 'none'), ('r90m8', 'none'), ('r91', 'A_none'), ('r91', 'B_none'), ('r93', 'none')]
PA = PA[[ (a, b) in set(NOREAD) for a, b in zip(PA['run'], PA['key'])]].copy(); PA['ok'] = (PA['pred'] == PA['gt']).astype(int); nr = PA.groupby('id').ok.agg(['sum', 'count'])
assert int(nr['count'].min()) == 12, nr['count'].value_counts()
strict = np.array([bool(G65.loc[i, 'strict']) for i in ids]); s12 = np.array([int(nr.loc[i, 'sum']) for i in ids])
COS = pd.read_csv(f'{A94}/answer_in_segment/cos_perq.csv').set_index('qid')['tbest_top']; top = np.array([COS.loc[i] == 1 for i in ids])
GR = [('全部', np.ones(n, bool)), ('全部记住对、有界错：12 次不读都错', strict & (s12 == 0)), ('同组：时对时错', strict & (s12 > 0) & (s12 < 12)), ('同组：12 次都对', strict & (s12 == 12)),
      ('有界对、全部记住错', np.array([bool(G65.loc[i, 'reverse']) for i in ids])), ('两者都对', np.array([bool(G65.loc[i, 'bothright']) for i in ids]))]
GR2 = [('全部', np.ones(n, bool)), ('证据重叠块的 WeMM 把正确项排第一', top), ('不排第一', ~top)]
L = []; P = L.append
P(f"视频 {len(vr)}，题 {n}；51 题拆分：12 次不读都错 {int((strict & (s12 == 0)).sum())}、时对时错 {int((strict & (s12 > 0) & (s12 < 12)).sum())}、12 次都对 {int((strict & (s12 == 12)).sum())}；WeMM 排第一 {int(top.sum())} / 不排第一 {int((~top).sum())}"); P('')
LG = {k: np.array([r['lg'][k] for r in rows]) for k in rows[0]['lg']}
RT = {k: (v.argmax(1) == gt).astype(float) for k, v in LG.items()}
for b in range(5): RT[f'T_rand_b{b}'] = np.mean([RT[f'T_rand{s}_b{b}'] for s in range(5)], 0)
def cnt(k, m): x = RT[k][m]; return f'{x.sum():.0f}（{100 * x.mean():.1f}）' if abs(x.sum() - round(x.sum())) < 1e-9 else f'{x.sum():.1f}（{100 * x.mean():.1f}）'
def table(keys, groups, title):
    P(title); P(''); P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in groups) + ' |'); P('|---|' + '---|' * len(groups))
    for k, nm in keys: P(f'| {nm} | ' + ' | '.join(cnt(k, m) for _, m in groups) + ' |')
    P('')
NM = {'T': '训练后 本视频', 'TX': '训练后 别的视频（同位置）', 'U': '未训练 本视频', 'UX': '未训练 别的视频（同位置）'}
K1 = [('none', '不读片段')]
for sec in ('T', 'TX', 'U', 'UX'): K1 += [(f'{sec}_all_b{b}', f'{NM[sec]}，证据组 +{b}') for b in range(5)]
K1 += [(f'T_rand_b{b}', f'训练后 本视频，随机非证据组 +{b}（5 次平均）') for b in range(5)]
table(K1, GR, '## 表 1 强制指向证据组（读全部片段，证据组注意力分数 +b）：答对数（正确率 %）')
# ---- attention enrichment
P('## 表 2 b = 0 时问题 token 对片段区的注意力（各头平均，8 层平均）'); P('')
P('| 读法 | 片段区总份额（全部问题 token / 最后一个 token） | 证据组占片段区的份额（全部 token / 最后一个） | 均匀分配时 | 富集倍数（全部 token / 最后一个） | 同视频不同题的组分布相关（均值） |'); P('|---|---|---|---|---|---|')
for k, nm in (('T_all_b0', NM['T']), ('TX_all_b0', NM['TX']), ('U_all_b0', NM['U']), ('Tpos_all_b0', '训练后 本视频，全部 K 转到最新段的位置')):
    segA, segL, evA, evL, uni, cor = [], [], [], [], [], {}
    for r in rows:
        a = r['att'][k]; gd = np.array(a['gdist']); la = np.array(a['last']); ts = np.array(a['tok_seg'])
        segA.append(ts.mean()); segL.append(la.sum(1).mean())
        if r['evg']:
            te = np.array(a['tok_ev']); evA.append((te.sum(1) / ts.sum(1).clip(1e-12)).mean()); evL.append((la[:, r['evg']].sum(1) / la.sum(1).clip(1e-12)).mean()); uni.append(len(r['evg']) / r['G'])
        cor.setdefault(r['video'], []).append(gd.mean(0) / max(gd.mean(0).sum(), 1e-12))
    cc = []
    for v_, X in cor.items():
        X = np.array(X)
        if len(X) > 1: C = np.corrcoef(X); cc.append(C[np.triu_indices(len(X), 1)].mean())
    P(f'| {nm} | {np.mean(segA):.3f} / {np.mean(segL):.3f} | {np.mean(evA):.3f} / {np.mean(evL):.3f} | {np.mean(uni):.3f} | {np.mean(evA) / np.mean(uni):.2f} / {np.mean(evL) / np.mean(uni):.2f} | {np.mean(cc):.3f} |')
P('')
# ---- position control
pos = np.array([(r['ev'][0] + r['ev'][1]) / 2 / r['nC'] for r in rows])
GRP = [('全部', np.ones(n, bool)), ('证据在视频前 1/4', pos < 0.25), ('证据在视频后一半', pos >= 0.5)] + GR[1:]
table([('none', '不读片段'), ('T_all_b0', '训练后 本视频，原位置'), ('Tpos_all_b0', '训练后 本视频，全部 K 转到最新段的位置'), ('T_all_b2', '原位置，证据组 +2'), ('Tpos_all_b2', '转到最新段位置，证据组 +2')], GRP, '## 表 3 位置对照：答对数（正确率 %）')
# ---- translation
EVO = {}
for f in glob.glob('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/lvb_evonly/p*.jsonl'):
    for l in open(f):
        e = json.loads(l); res = e['res'] if isinstance(e['res'], dict) else ast.literal_eval(e['res']); EVO[int(e['uid'])] = (res, 'ABCD'.index(e['answer']))
hasE = np.array([i in EVO for i in ids])
for key, lab in (('evidence only, 1 fps, 320x240', 'ev1'), ('evidence only, 2 fps, 448x336', 'ev2'), ('question only', 'evq')):
    RT[f'ref_{lab}'] = np.array([float(np.argmax(EVO[i][0][key]) == EVO[i][1]) if (i in EVO and key in EVO[i][0]) else np.nan for i in ids])
K3 = [('mask_qonly', '只给问题（细节库与最近窗口遮掉）'), ('mask_T_ev', '只读证据组：训练后 本视频'), ('mask_U_ev', '只读证据组：未训练 本视频'),
      ('mask_TX_ev', '同位置：训练后 别的视频'), ('mask_UX_ev', '同位置：未训练 别的视频'), ('none', '参考：完整有界流、不读片段')]
table(K3, GR2 + GR[1:], '## 表 4 翻译测试：答对数（正确率 %）')
sub = hasE
P(f'在有原始证据片段结果的 {int(sub.sum())} 题上（memory_splice/results/lvb_evonly/p*.jsonl，ms-38）：'); P('')
P('| 读法 | ' + ' | '.join(f'{g}（{int((m & sub).sum())}）' for g, m in GR2) + ' |'); P('|---|' + '---|' * len(GR2))
for k, nm in K3 + [('ref_evq', '原始结果：只给问题'), ('ref_ev1', '原始结果：只看证据片段 1 fps 320×240'), ('ref_ev2', '原始结果：只看证据片段 2 fps 448×336')]:
    P(f'| {nm} | ' + ' | '.join(f'{np.nansum(RT[k][m & sub]):.0f}（{100 * np.nanmean(RT[k][m & sub]):.1f}）' for _, m in GR2) + ' |')
P('')
# ---- paired differences
rng = np.random.default_rng(95)
def boot(d, mask):
    vv = sorted(set(vid[mask])); ix = {v: np.where((vid == v) & mask)[0] for v in vv}; e = d[mask].sum()
    bs = [sum(d[ix[vv[j]]].sum() for j in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.1f} [{lo:+.1f}, {hi:+.1f}]'
PR = [('T_all_b0', 'none'), ('T_all_b2', 'T_all_b0'), ('T_all_b4', 'T_all_b0'), ('T_all_b2', 'TX_all_b2'), ('T_all_b4', 'TX_all_b4'), ('T_all_b2', 'T_rand_b2'), ('T_all_b4', 'T_rand_b4'),
      ('U_all_b2', 'UX_all_b2'), ('Tpos_all_b0', 'T_all_b0'), ('Tpos_all_b2', 'T_all_b2'), ('mask_T_ev', 'mask_qonly'), ('mask_T_ev', 'mask_TX_ev'), ('mask_U_ev', 'mask_UX_ev'), ('mask_T_ev', 'mask_U_ev')]
GP = [GR[0], ('51 题', strict), GR[1], GR[2], GR2[1], GR2[2]]
P('## 表 5 同作业配对差（题数，95% 视频自助 10,000 次；随机组为 5 次平均）'); P('')
P('| 比较 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GP) + ' |'); P('|---|' + '---|' * len(GP))
for a, b in PR: P(f'| {a} − {b} | ' + ' | '.join(boot(RT[a] - RT[b], m) for _, m in GP) + ' |')
P('')
# ---- leave-one-video-out letter debiasing (devil's analysis): remove each read's mean letter shift vs its reference, estimated on other videos
def debias(k, ref):
    c = lambda X: X - X.mean(1, keepdims=True); d = c(LG[k]) - c(LG[ref]); out = LG[k].copy().astype(float)
    for v_ in set(vid): m = vid == v_; out[m] = LG[k][m] - d[~m].mean(0)
    return (out.argmax(1) == gt).astype(float)
P('## 表 6 留一视频去掉平均字母偏移后的答对数（每个读法相对其参照：读全部片段对"不读片段"，只读证据组对"只给问题"）'); P('')
P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GP) + ' |'); P('|---|' + '---|' * len(GP))
for k in ['T_all_b0', 'T_all_b2', 'T_all_b4', 'TX_all_b2', 'TX_all_b4', 'U_all_b0', 'U_all_b2', 'Tpos_all_b0', 'Tpos_all_b2']:
    x = debias(k, 'none'); P(f'| {k}（参照 none {int(RT["none"].sum())}） | ' + ' | '.join(f'{x[m].sum():.0f}' for _, m in GP) + ' |')
for k in ['mask_T_ev', 'mask_U_ev', 'mask_TX_ev', 'mask_UX_ev']:
    x = debias(k, 'mask_qonly'); P(f'| {k}（参照 mask_qonly {int(RT["mask_qonly"].sum())}） | ' + ' | '.join(f'{x[m].sum():.0f}' for _, m in GP) + ' |')
P(''); I = [v['info'] for v in vr]
P(f"- 预算：逐块'流+片段−底座'最大值 {max(x['budget']['over_base_max'] for x in I)}；平均组数 {np.mean([x['G'] for x in I]):.1f}；平均证据组数 {np.mean([len(r['evg']) for r in rows]):.2f}；合并总数 {sum(x['merges'] for x in I)}")
P(f"- GPU 计时合计 {sum(sum(v['sec'].values()) for v in vr) / 3600:.2f} 小时；" + ', '.join(sorted(set(v['gpu'] for v in vr))))
open(f'{D}/an95_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
