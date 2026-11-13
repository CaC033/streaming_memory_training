"""ovo-99 LVBench analysis. --mode s3: results/r99/lvb314 (ovo-51's 20 videos / 314 q; groups as ovo-95/96/98).
--mode s4: results/r99/lvbfull (103 videos / 1,549 q; by video length, question type, results/r66/groups54.csv). -> results/r99/an99_<mode>_out.md"""
import json, glob, sys, numpy as np, pandas as pd
MODE = sys.argv[1] if len(sys.argv) > 1 else 's3'
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f"{B}/results/r99/{'lvb314' if MODE == 's3' else 'lvbfull'}"; A94 = f'{B}/analysis_ovo94'
rows, vr = [], []
for f in sorted(glob.glob(f'{D}/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vr).append(r)
n = len(rows); vid = np.array([r['video'] for r in rows]); ids = [int(r['id']) for r in rows]; gt = np.array([r['gt'] for r in rows])
LG = {k: np.array([r['lg'][k] for r in rows]) for k in rows[0]['lg']}; RT = {k: (v.argmax(1) == gt).astype(float) for k, v in LG.items()}
L = []; P = L.append; rng = np.random.default_rng(99)
if MODE == 's3':
    G65 = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id'); PA = pd.read_csv(f'{A94}/stats_design/perq_all.csv.gz')
    NOREAD = [('r84', 'C0'), ('r86', 'c0'), ('r88', 'base'), ('r89', 'base'), ('r89', '1024_none'), ('r89', '512_none'), ('r89', '256_none'), ('r90m1', 'none'), ('r90m8', 'none'), ('r91', 'A_none'), ('r91', 'B_none'), ('r93', 'none')]
    PA = PA[[(a, b) in set(NOREAD) for a, b in zip(PA['run'], PA['key'])]].copy(); PA['ok'] = (PA['pred'] == PA['gt']).astype(int); nr = PA.groupby('id').ok.agg(['sum', 'count'])
    strict = np.array([bool(G65.loc[i, 'strict']) for i in ids]); s12 = np.array([int(nr.loc[i, 'sum']) for i in ids])
    COS = pd.read_csv(f'{A94}/answer_in_segment/cos_perq.csv').set_index('qid')['tbest_top']; top = np.array([COS.loc[i] == 1 for i in ids])
    pos = np.array([(r['ev'][0] + r['ev'][1]) / 2 / r['nC'] for r in rows])
    GR = [('全部', np.ones(n, bool)), ('WeMM 把正确项排第一', top), ('不排第一', ~top), ('全部记住对、有界错', strict), ('其中 12 次不读都错', strict & (s12 == 0)),
          ('其中时对时错', strict & (s12 > 0) & (s12 < 12)), ('其中 12 次都对', strict & (s12 == 12)), ('有界对、全部记住错', np.array([bool(G65.loc[i, 'reverse']) for i in ids])),
          ('两者都对', np.array([bool(G65.loc[i, 'bothright']) for i in ids])), ('证据在视频前 1/4', pos < 0.25), ('证据在视频后一半', pos >= 0.5)]
    NM = {'N': '新投影层（系统内训练） 本视频', 'NX': '新投影层 别的视频（同位置）', 'O': 'ovo-97 投影层 本视频', 'OX': 'ovo-97 投影层 别的视频（同位置）'}
else:
    g54 = pd.read_csv(f'{B}/results/r66/groups54.csv'); g54 = dict(zip(g54['id'].astype(int), g54['n54_group'])) if 'id' in g54 else {}
    grp = np.array([g54.get(i, '?') for i in ids]); mins = np.array([r['nC'] / 60 for r in rows]); task = np.array([r['task'] for r in rows])
    GR = [('全部', np.ones(n, bool)), ('视频 < 30 分钟', mins < 30), ('30–60 分钟', (mins >= 30) & (mins < 60)), ('60–90 分钟', (mins >= 60) & (mins < 90)), ('≥ 90 分钟', mins >= 90)]
    GR2 = [(f'题型 {t}', task == t) for t in sorted(set(task))]
    NMG = {'right': '全部记住对、有界也对', 'strict_lost': '全部记住对、有界错', 'reverse': '有界对、全部记住错', 'other': '两者都错', 'wide_only': '只有宽设置对'}
    GR3 = [(NMG.get(g, g), grp == g) for g in ('right', 'strict_lost', 'reverse', 'other', 'wide_only') if (grp == g).any()]
    NM = {'N': '新投影层（系统内训练） 本视频', 'NX': '新投影层 别的视频（同位置）'}
def cnt(k, m): x = RT[k][m]; return f'{x.sum():.0f}（{100 * x.mean():.1f}）' if m.sum() else '—'
def table(keys, groups, title):
    P(title); P(''); P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in groups) + ' |'); P('|---|' + '---|' * len(groups))
    for k, nm in keys: P(f'| {nm} | ' + ' | '.join(cnt(k, m) for _, m in groups) + ' |')
    P('')
def boot(d, mask):
    vv = sorted(set(vid[mask])); ix = {v: np.where((vid == v) & mask)[0] for v in vv}; e = d[mask].sum()
    if not vv: return '—'
    bs = [sum(d[ix[vv[j]]].sum() for j in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
def dtable(pairs, groups, title):
    P(title); P(''); P('| 比较 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in groups) + ' |'); P('|---|' + '---|' * len(groups))
    for a, b in pairs: P(f'| {a} − {b} | ' + ' | '.join(boot(RT[a] - RT[b], m) for _, m in groups) + ' |')
    P('')
P(f'视频 {len(vr)}，题 {n}'); P('')
K1 = [('none', '不读片段（底座）')] + [(f'{s}_all', f'读全部片段：{NM[s]}') for s in NM]
if MODE == 's3':
    table(K1, GR, '## 表 1 完整系统（细节库与最近窗口都在）：答对数（正确率 %）')
    K2 = [('mask_qonly_prefixpos', '只给问题（问题紧接提示）')] + [(f'mask_L2_{s}', f'提示后直接算的片段 K/V：{NM[s]}') for s in NM] + [('mask_qonly_streampos', '只给问题（问题在流末位置）')]
    K2 += [(f'mask_L3_{s}', f'流里旁路写入，不合并：{NM[s]}') for s in NM] + [(f'mask_L4_{s}', f'合并后，含证据块的组：{NM[s]}') for s in NM] + [(f'mask_L4r_{s}', f'合并后，按原始证据时间段取组：{NM[s]}') for s in NM]
    table(K2, GR, '## 表 2 遮掉细节库与最近窗口，只读证据部分：答对数（正确率 %）')
    GP = [GR[0], GR[1], GR[2], GR[3], GR[4], GR[9], GR[10]]
    dtable([('N_all', 'none'), ('N_all', 'NX_all'), ('N_all', 'O_all'), ('O_all', 'none'), ('O_all', 'OX_all'), ('mask_L3_N', 'mask_L3_NX'), ('mask_L3_N', 'mask_L3_O'), ('mask_L3_N', 'mask_qonly_streampos'),
            ('mask_L4_N', 'mask_L4_NX'), ('mask_L4_N', 'mask_L4_O'), ('mask_L4r_N', 'mask_L4r_NX'), ('mask_L2_N', 'mask_L2_O'), ('mask_L2_N', 'mask_L2_NX'), ('mask_L3_N', 'mask_L2_N'), ('mask_L4_N', 'mask_L3_N')], GP,
           '## 表 3 同作业配对差（题数，95% 视频自助 10,000 次）')
    a, b, c_ = int(RT['N_all'].sum()), int(RT['none'].sum()), int(RT['NX_all'].sum())
    P(f"- 进入阶段 4 的门槛：新投影层读全部（本视频）{a} ≥ 不读 {b}：{'是' if a >= b else '否'}；本视频 − 别的视频 = {a - c_:+d} > 0：{'是' if a - c_ > 0 else '否'} → {'进入阶段 4' if (a >= b and a - c_ > 0) else '不进入阶段 4'}")
else:
    table(K1, GR + GR2 + GR3, '## 表 1 全 LVBench：答对数（正确率 %），按视频长度、题型和先前分组')
    dtable([('N_all', 'none'), ('N_all', 'NX_all'), ('NX_all', 'none')], GR + GR2 + GR3, '## 表 2 配对差（题数，95% 视频自助 10,000 次）')
P(f"- 预算：逐块'流+片段−底座'最大值 {max(v['info']['budget']['over_base_max'] for v in vr)}；GPU 计时合计 {sum(sum(v['sec'].values()) for v in vr) / 3600:.2f} 小时；{', '.join(sorted(set(v['gpu'] for v in vr)))}；投影层 {sorted(set(v['ckpt'] for v in vr))}")
open(f'{B}/results/r99/an99_{MODE}_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
