"""ovo-89 analysis: prints all tables (report copies them). results/r89/v/*.jsonl -> results/r89/an89_out.md, summary89.json"""
import json, glob, os, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r89'
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; FIT = VALL[:10]
rows, vrows = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vrows).append(r)
n = len(rows); vid = np.array([r['video'] for r in rows]); ids = [r['id'] for r in rows]
G65 = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id')
GR = {'全部': np.ones(n, bool), '全部记住对、有界错': np.array([bool(G65.loc[i, 'strict']) for i in ids]),
      '有界对、全部记住错': np.array([bool(G65.loc[i, 'reverse']) for i in ids]), '两者都对': np.array([bool(G65.loc[i, 'bothright']) for i in ids])}
CAPS = ['1024', '512', '256']; RDS = ['none', 'all', 'off1', 'off2', 'off3', 's10', 's20', 't5', 't10']; SEGR = RDS[1:]
NM = {'none': '不读片段（细节库已缩小）', 'all': '读全部片段', 'off1': '全部，片段 logit −1', 'off2': '全部，片段 logit −2', 'off3': '全部，片段 logit −3',
      's10': '全部，片段注意力份额 ≤10%', 's20': '全部，片段注意力份额 ≤20%', 't5': '问题+选项最相关 5 组', 't10': '问题+选项最相关 10 组', 'other': '读别的视频的全部片段'}
KEYS = ['base'] + [f'{c}_{r}' for c in CAPS for r in RDS] + ['1024_other']
RT = {k: np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in rows]) for k in KEYS}
rng = np.random.default_rng(89)
def boot(d, mask):
    vv = sorted(set(vid[mask])); ix = {v: np.where((vid == v) & mask)[0] for v in vv}; e = d[mask].sum(); bs = []
    for _ in range(10000): bs.append(sum(d[ix[vv[j]]].sum() for j in rng.integers(0, len(vv), len(vv))))
    lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
L = []; P = lambda s='': L.append(s); S = {}
lab = lambda k: '底座（无片段）' if k == 'base' else f'上限 {k.split("_")[0]}：{NM[k.split("_")[1]]}'
P(f'视频 {len(vrows)}，题 {n}；拟合视频（0–9）：{", ".join(FIT)}；报告视频（10–19）：{", ".join(VALL[10:])}'); P()
def grp_table(keys, mask_all, ref='base', title=''):
    P(title); P()
    P('| 读法 | ' + ' | '.join(f'{g}（{int((m & mask_all).sum())} 题）答对 / 与{"底座" if ref == "base" else "对照"}差 / 只它对·只对照对' for g, m in GR.items()) + ' |'); P('|---|' + '---|' * len(GR))
    for k in keys:
        cells = []
        for g, m in GR.items():
            mm = m & mask_all; d = RT[k] - RT[ref]
            cells.append(f'{int(RT[k][mm].sum())} / {boot(d, mm) if k != ref else "—"} / {int((d[mm] > 0).sum())}·{int((d[mm] < 0).sum())}')
        P(f'| {lab(k)} | ' + ' | '.join(cells) + ' |')
    P()
ALL = np.ones(n, bool); fitm = np.isin(vid, FIT); testm = ~fitm
grp_table(KEYS, ALL, title='## 表 1 全部读法，20 个视频（每格：答对 / 与底座的配对差 [95% 视频自助] / 只它对·只底座对）')
P('## 表 2 每个上限在拟合视频（0–9）上选出的读片段读法，在报告视频（10–19）上的结果'); P()
P('| 上限 | 拟合视频上各读法答对（底座 ' + str(int(RT['base'][fitm].sum())) + '） | 选出 |'); P('|---|---|---|')
best = {}
for c in CAPS:
    sc = {r: int(RT[f'{c}_{r}'][fitm].sum()) for r in SEGR}; b = max(SEGR, key=lambda r: (sc[r], -SEGR.index(r))); best[c] = b
    P(f'| {c} | ' + '，'.join(f'{NM[r]} {sc[r]}' for r in SEGR) + f' | {NM[b]} |')
P(); S['best_on_fit'] = best
grp_table(['base'] + [f'{c}_{best[c]}' for c in CAPS] + [f'{c}_none' for c in CAPS], testm, title='报告视频（10–19）：')
grp_table([f'{c}_{best[c]}' for c in CAPS], ALL, title='同样选出的读法在全部 20 个视频上：')
P('## 表 3 内容对照（上限 1024）：自己的片段 vs 别的视频的片段；读全部片段 vs 不读'); P()
grp_table(['1024_other', '1024_all'], ALL, ref='1024_other', title='与"读别的视频的全部片段"相比：')
for c in CAPS: grp_table([f'{c}_all', f'{c}_t5', f'{c}_t10', f'{c}_s20', f'{c}_s10'], ALL, ref=f'{c}_none', title=f'上限 {c}，与同一流"不读片段"相比：')
P('## 表 4 回答时最后一个 token 上片段区得到的注意力份额（8 个层平均，各题平均；括号内为各层最大的题均值）'); P()
P('| 读法 | ' + ' | '.join(f'上限 {c}' for c in CAPS) + ' |'); P('|---|---|---|---|')
for r in SEGR + ['other']:
    cells = []
    for c in CAPS:
        k = f'{c}_{r}'
        if k not in rows[0]['sh']: cells.append('—'); continue
        A = np.array([[x[3] for x in q['sh'][k]] for q in rows]); cells.append(f'{A.mean():.3f}（{A.mean(0).max():.3f}）')
    P(f'| {NM[r]} | ' + ' | '.join(cells) + ' |')
for c in CAPS:
    for r, cp in (('s10', 0.10), ('s20', 0.20)):
        A = np.array([[x[3] for x in q['sh'][f'{c}_{r}']] for q in rows]); S[f'share_max_{c}_{r}'] = float(A.max()); assert A.max() <= cp + 1e-3, (c, r, A.max())
sc = [v['info']['scap'] for v in vrows]; P(); P(f'- 份额上限生效比例（头×问题 token×层，跨两种上限）：{sum(x["over"] for x in sc) / max(1, sum(x["n"] for x in sc)):.3f}')
P(); P('## 表 5 选组命中证据所在片段的比例（有证据组的题）'); P()
for c in CAPS:
    hs = [q['sel'][c] for q in rows if q['sel'][c]['F']]; ng = np.mean([q['sel'][c]['ngroups'] for q in rows])
    P(f'- 上限 {c}：平均组数 {ng:.1f}；前 5 组命中 {np.mean([h["t5_hit"] for h in hs]):.3f}，前 10 组命中 {np.mean([h["t10_hit"] for h in hs]):.3f}（{len(hs)} 题）')
P(); P('## 表 6 预算（每个视频结束时，8 个全注意力层合计条目）'); P()
P('| 上限 | 片段区条目（8 层合计，视频平均） | 底座总条目（平均） | 片段占比 | 逐块"流+片段 − 底座"最大值（全部视频） | 被剪的次数（平均） |'); P('|---|---|---|---|---|---|')
for c in CAPS:
    I = [v['info'][c] for v in vrows]; se = np.mean([x['seg_entries_total_end'] for x in I]); bt = np.mean([x['base_total_end'] for x in I])
    P(f'| {c} | {se:.0f} | {bt:.0f} | {se / bt:.3f} | {max(x["totals_minus_base"]["max"] for x in I)} | {np.mean([x["stream"].get("n_trim", 0) for x in I]):.0f} |')
gs = sum(sum(v2 for k2, v2 in v['sec'].items()) for v in vrows); P(); P(f'- GPU 计时合计（视觉+流+读）：{gs / 3600:.2f} 小时；GPU：' + ', '.join(sorted(set(v['gpu'] for v in vrows))))
S.update(right={k: int(RT[k].sum()) for k in KEYS}, n=n, nvideos=len(vrows))
open(f'{D}/an89_out.md', 'w').write('\n'.join(L) + '\n'); json.dump(S, open(f'{D}/summary89.json', 'w'), indent=1, ensure_ascii=False); print('\n'.join(L))
