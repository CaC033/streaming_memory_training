"""ovo-96 analysis: results/r96/v -> results/r96/an96_out.md. Groups as in ovo-95 (an65 51/24/157; 51 split by the 12 no-read runs;
176/138 = cos_perq tbest_top). References: ovo-85 per-question reads (results/r85/lvb/v), ovo-95 masked reads (results/r95/v), raw evidence clips (ms-38)."""
import json, glob, ast, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r96'; A94 = f'{B}/analysis_ovo94'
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
EVO = {}
for f in glob.glob('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/lvb_evonly/p*.jsonl'):
    for l in open(f):
        e = json.loads(l); res = e['res'] if isinstance(e['res'], dict) else ast.literal_eval(e['res']); EVO[int(e['uid'])] = (res, 'ABCD'.index(e['answer']))
hasE = np.array([i in EVO for i in ids])
GR = [('全部', np.ones(n, bool)), ('有原始片段结果', hasE), ('WeMM 把正确项排第一', top), ('不排第一', ~top), ('全部记住对、有界错', strict),
      ('其中 12 次不读都错', strict & (s12 == 0)), ('其中时对时错', strict & (s12 > 0) & (s12 < 12)), ('其中 12 次都对', strict & (s12 == 12)),
      ('有界对、全部记住错', np.array([bool(G65.loc[i, 'reverse']) for i in ids])), ('两者都对', np.array([bool(G65.loc[i, 'bothright']) for i in ids]))]
LG = {k: np.array([r['lg'][k] for r in rows]) for k in rows[0]['lg']}
RT = {k: (v.argmax(1) == gt).astype(float) for k, v in LG.items()}
# ---- external references
R95 = {}
for f in glob.glob(f'{B}/results/r95/v/*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['kind'] == 'q': R95[int(r['id'])] = r
for k in ('mask_U_ev', 'mask_qonly', 'mask_UX_ev'):
    RT[f'o95_{k}'] = np.array([float(np.argmax(R95[i]['lg'][k]) == R95[i]['gt']) for i in ids]); LG[f'o95_{k}'] = np.array([R95[i]['lg'][k] for i in ids])
R85 = {}
for f in glob.glob(f'{B}/results/r85/lvb/v/*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind', 'q') == 'q' and 'id' in r: R85[int(r['id'])] = r
K85 = json.load(open(f'{D}/k85.json'))   # {'evonly': [path...], 'qonly': [path...]} picked after inspecting the ovo-85 file
def dig(r, p):
    for s in p: r = r[s]
    return r
for nm, p in K85.items():
    LG[f'o85_{nm}'] = np.array([dig(R85[i], p) for i in ids]); RT[f'o85_{nm}'] = (LG[f'o85_{nm}'].argmax(1) == gt).astype(float)
for key, lab in (('evidence only, 1 fps, 320x240', 'ev1'), ('evidence only, 2 fps, 448x336', 'ev2'), ('question only', 'evq')):
    RT[f'ref_{lab}'] = np.array([float(np.argmax(EVO[i][0][key]) == EVO[i][1]) if (i in EVO and key in EVO[i][0]) else np.nan for i in ids])
L = []; P = L.append
P(f"视频 {len(vr)}，题 {n}；有原始片段结果 {int(hasE.sum())}（2 fps {int(np.isfinite(RT['ref_ev2']).sum())}）；无证据块的题 {sum(1 for r in rows if not r['evt'])}；原始片段定义下无组的题 {sum(1 for r in rows if not r['graw'])}"); P('')
def cnt(k, m):
    x = RT[k][m]; x = x[np.isfinite(x)]
    return f'{x.sum():.0f}（{100 * x.mean():.1f}）' if len(x) else '—'
NM = {'qonly_prefixpos': '只给问题，问题紧接提示（第 1、2 级的位置）', 'L1_own': '1 级：片段软 token 直接放在问题前', 'L1s_own': '1 级复核：两遍写法（先存 K/V 和线性状态再读）',
      'L2_own': '2 级：只留片段 K/V，线性层状态回到提示后', 'L2b_own': '2b 级：只留线性层状态，丢片段 K/V',
      'qonly_streampos': '只给问题，问题放在流末位置（第 3、4 级的位置）', 'L3p_own': '3 级（转回 2 级位置）：流里旁路算出的 K/V，不合并',
      'L3_own': '3 级：流里旁路算出的 K/V，原位置，不合并', 'L4_own': '4 级：合并到 512 上限（最少计数对）', 'L4r_own': '4 级，证据按 ovo-95 原始片段定义',
      'ovo95path_qonly': 'ovo-95 原路径：只给问题（提示少最后一个词元）', 'ovo95path_L4r_own': 'ovo-95 原路径：4 级原始片段定义',
      'o95_mask_qonly': '参考 ovo-95：只给问题', 'o95_mask_U_ev': '参考 ovo-95：未训练 只读证据组', 'o85_evonly': '参考 ovo-85：只读证据片段', 'o85_qonly': '参考 ovo-85：只给问题',
      'ref_evq': '原始：只给问题', 'ref_ev1': '原始：只看证据片段 1 fps 320×240', 'ref_ev2': '原始：只看证据片段 2 fps 448×336'}
KEYS = ['qonly_prefixpos', 'L1_own', 'L1s_own', 'L2_own', 'L2b_own', 'qonly_streampos', 'L3p_own', 'L3_own', 'L4_own', 'L4r_own', 'ovo95path_qonly', 'ovo95path_L4r_own', 'o95_mask_qonly', 'o95_mask_U_ev'] + [f'o85_{k}' for k in K85] + ['ref_evq', 'ref_ev1', 'ref_ev2']
P('## 表 1 各级答对数（正确率 %），本视频片段'); P('')
P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GR) + ' |'); P('|---|' + '---|' * len(GR))
for k in KEYS: P(f'| {NM[k]} | ' + ' | '.join(cnt(k, m) for _, m in GR) + ' |')
P('')
P('## 表 2 别的视频片段（同块序号）答对数（正确率 %）'); P('')
P('| 级 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GR) + ' |'); P('|---|' + '---|' * len(GR))
for lv in ('L1', 'L2', 'L2b', 'L3p', 'L3', 'L4', 'L4r'): P(f'| {lv} 别的视频 | ' + ' | '.join(cnt(f'{lv}_oth', m) for _, m in GR) + ' |')
P('')
rng = np.random.default_rng(96)
def boot(d, mask):
    ok = mask & np.isfinite(d); vv = sorted(set(vid[ok])); ix = {v: np.where((vid == v) & ok)[0] for v in vv}; e = d[ok].sum()
    bs = [sum(d[ix[vv[j]]].sum() for j in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
GP = [GR[0], GR[1], GR[2], GR[3], GR[4], GR[5]]
PR = [('L1_own', 'qonly_prefixpos'), ('L1_own', 'L1_oth'), ('L2_own', 'L1_own'), ('L2_own', 'L2_oth'), ('L2_own', 'qonly_prefixpos'), ('L2b_own', 'L1_own'), ('L2b_own', 'L2b_oth'),
      ('L3p_own', 'L2_own'), ('L3p_own', 'L3p_oth'), ('L3_own', 'L3p_own'), ('L3_own', 'L3_oth'), ('L3_own', 'qonly_streampos'), ('L4_own', 'L3_own'), ('L4_own', 'L4_oth'),
      ('L4r_own', 'L4_own'), ('L4r_own', 'L4r_oth'), ('ovo95path_L4r_own', 'L4r_own'), ('ovo95path_qonly', 'qonly_streampos'), ('qonly_streampos', 'qonly_prefixpos')]
P('## 表 3 同作业配对差（题数，95% 视频自助 10,000 次）'); P('')
P('| 比较 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GP) + ' |'); P('|---|' + '---|' * len(GP))
for a, b in PR: P(f'| {a} − {b} | ' + ' | '.join(boot(RT[a] - RT[b], m) for _, m in GP) + ' |')
P('')
P('## 表 4 与先前作业逐题对照（同一读法应完全一致）'); P('')
P('| 本作业 | 先前 | 两边答对数 | 逐题答案一致 | logit 最大绝对差 |'); P('|---|---|---|---|---|')
for a, b in [('ovo95path_qonly', 'o95_mask_qonly'), ('ovo95path_L4r_own', 'o95_mask_U_ev'), ('L4r_oth', 'o95_mask_UX_ev'), ('L1_own', 'o85_evonly'), ('qonly_prefixpos', 'o85_qonly')]:
    if b not in LG: continue
    ag = (LG[a].argmax(1) == LG[b].argmax(1)).sum(); P(f'| {a} | {b} | {int(RT[a].sum())} / {int(RT[b].sum())} | {ag}/{n} | {np.abs(LG[a] - LG[b]).max():.4f} |')
P(''); I = [v['info'] for v in vr]
P(f"- 预算：逐块'流+片段−底座'最大值 {max(x['budget']['over_base_max'] for x in I)}；平均组数 {np.mean([x['G'] for x in I]):.1f}；合并总数 {sum(x['merges'] for x in I)}；平均证据块 {np.mean([len(r['evt']) for r in rows]):.2f}，平均证据组（ovo-85 定义 / 原始片段定义）{np.mean([len(r['g85']) for r in rows]):.2f} / {np.mean([len(r['graw']) for r in rows]):.2f}")
P(f"- GPU 计时合计 {sum(sum(v['sec'].values()) for v in vr) / 3600:.2f} 小时；" + ', '.join(sorted(set(v['gpu'] for v in vr))))
open(f'{D}/an96_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
