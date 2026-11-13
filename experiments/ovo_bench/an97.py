"""ovo-97 analysis -> results/r97/an97_out.md. NExT-QA held-out (results/r97/runs/eval_*_held_perq.jsonl) and LVBench ovo-96 masked setting
(results/r97/lvb). Groups for LVBench as ovo-96 (an65 51/24/157; 51 split by the 12 no-read runs; WeMM first 176/138; raw-clip subset 181)."""
import json, glob, ast, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r97'; A94 = f'{B}/analysis_ovo94'
L = []; P = L.append; rng = np.random.default_rng(97)
def boot(d, mask, vid):
    ok = mask & np.isfinite(d); vv = sorted(set(vid[ok])); ix = {v: np.where((vid == v) & ok)[0] for v in vv}; e = d[ok].sum()
    bs = [sum(d[ix[vv[j]]].sum() for j in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
def cnt(x, m):
    x = x[m]; x = x[np.isfinite(x)]
    return f'{x.sum():.0f}（{100 * x.mean():.1f}）' if len(x) else '—'
# ---------------- training
TR = json.load(open(f'{D}/runs/kvonly_distill.json')); T85 = json.load(open(f'{B}/results/r85/runs/abl_distill.json'))
P('## 表 0 训练（开发集 68 个视频，按各自读法答对数；最后 100 步平均训练损失）'); P('')
P('| 投影层 | 训练与开发集读法 | 开发集答对数（每 200 步） | 选中的步 | 描述 KL | 隐藏态 1−cos | 每步秒数 | 训练分钟 |'); P('|---|---|---|---|---|---|---|---|')
for nm, r, rd in (('旧（ovo-85）', T85, '直接放'), ('新（本作业）', TR, '只留 K/V')):
    dv = [f"{x['step'] + 1}:{x['dev']['right']}" for x in r['log'] if 'dev' in x]; lg = r['log'][-100:]
    P(f"| {nm} | {rd} | {' '.join(dv)} | {r['best_step']} | {np.mean([x['kl'] for x in lg]):.3f} | {np.mean([x['hid'] for x in lg]):.4f} | {np.mean([x['sec'] for x in r['log'][1:]]):.2f} | {r['minutes']} |")
P(f"开发集题数 {TR['log'][-1]['dev']['n']}"); P('')
# ---------------- NExT-QA
NQ = {}
for pn in ('old', 'new'):
    for pth in ('refeed', 'kvonly'):
        NQ[(pn, pth)] = [json.loads(l) for l in open(f'{D}/runs/eval_{pn}_{pth}_held_perq.jsonl')]
base = NQ[('old', 'refeed')]; n = len(base); vidN = np.array([r['video'] for r in base]); gtN = np.array([r['gt'] for r in base]); typ = np.array([r['type'][0] for r in base])
for k, rows in NQ.items(): assert [r['key'] for r in rows] == [r['key'] for r in base] and [r['video'] for r in rows] == list(vidN)
RN = {'qonly': np.array([float(np.argmax(r['qonly']) == r['gt']) for r in base]), 'teacher': np.array([float(np.argmax(r['teacher']) == r['gt']) for r in base])}
for (pn, pth), rows in NQ.items():
    for src in ('own', 'other'): RN[f'{pth}_{pn}_{src}'] = np.array([float(np.argmax(r[src]) == r['gt']) for r in rows])
GN = [('全部', np.ones(n, bool))] + [(f'题型 {t}', typ == t) for t in sorted(set(typ))]
NMN = {'qonly': '只给问题', 'teacher': '老师（真实画面）'}
for pn, pz in (('old', '旧投影层'), ('new', '新投影层')):
    for pth, pt in (('refeed', '直接放在问题前'), ('kvonly', '只留 K/V')):
        NMN[f'{pth}_{pn}_own'] = f'{pz}，{pt}，本片段'; NMN[f'{pth}_{pn}_other'] = f'{pz}，{pt}，别的片段'
KN = ['qonly', 'teacher'] + [f'{pth}_{pn}_{s}' for pn in ('old', 'new') for pth in ('refeed', 'kvonly') for s in ('own', 'other')]
P(f'## 表 1 NExT-QA 留出 {n} 题（{len(set(vidN))} 个视频）：答对数（正确率 %）'); P('')
P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GN) + ' |'); P('|---|' + '---|' * len(GN))
for k in KN: P(f'| {NMN[k]} | ' + ' | '.join(cnt(RN[k], m) for _, m in GN) + ' |')
P('')
PRN = [('kvonly_new_own', 'kvonly_old_own'), ('kvonly_new_own', 'refeed_old_own'), ('refeed_new_own', 'refeed_old_own'), ('kvonly_new_own', 'qonly'),
       ('refeed_old_own', 'refeed_old_other'), ('kvonly_old_own', 'kvonly_old_other'), ('refeed_new_own', 'refeed_new_other'), ('kvonly_new_own', 'kvonly_new_other')]
P('## 表 2 NExT-QA 配对差（题数，95% 视频自助 10,000 次）'); P('')
P('| 比较 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GN) + ' |'); P('|---|' + '---|' * len(GN))
for a, b in PRN: P(f'| {NMN[a]} − {NMN[b]} | ' + ' | '.join(boot(RN[a] - RN[b], m, vidN) for _, m in GN) + ' |')
P('')
# ---------------- LVBench
rows, vr = [], []
for f in sorted(glob.glob(f'{D}/lvb/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vr).append(r)
m = len(rows); vid = np.array([r['video'] for r in rows]); ids = [int(r['id']) for r in rows]; gt = np.array([r['gt'] for r in rows])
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
GR = [('全部', np.ones(m, bool)), ('有原始片段结果', hasE), ('WeMM 把正确项排第一', top), ('不排第一', ~top), ('全部记住对、有界错', strict),
      ('其中 12 次不读都错', strict & (s12 == 0)), ('其中时对时错', strict & (s12 > 0) & (s12 < 12)), ('其中 12 次都对', strict & (s12 == 12)),
      ('有界对、全部记住错', np.array([bool(G65.loc[i, 'reverse']) for i in ids])), ('两者都对', np.array([bool(G65.loc[i, 'bothright']) for i in ids]))]
RT = {k: np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in rows]) for k in rows[0]['lg']}
for key, lab in (('evidence only, 1 fps, 320x240', 'ev1'), ('evidence only, 2 fps, 448x336', 'ev2'), ('question only', 'evq')):
    RT[f'ref_{lab}'] = np.array([float(np.argmax(EVO[i][0][key]) == EVO[i][1]) if (i in EVO and key in EVO[i][0]) else np.nan for i in ids])
NML = {'qonly': '只给问题', 'ref_evq': '原始：只给问题', 'ref_ev1': '原始：只看证据片段 1 fps 320×240', 'ref_ev2': '原始：只看证据片段 2 fps 448×336'}
for pn, pz in (('old', '旧投影层'), ('new', '新投影层')):
    for pth, pt in (('refeed', '直接放在问题前'), ('kvonly', '只留 K/V')):
        NML[f'{pth}_{pn}_own'] = f'{pz}，{pt}，本视频'; NML[f'{pth}_{pn}_oth'] = f'{pz}，{pt}，别的视频'
KL_ = ['qonly'] + [f'{pth}_{pn}_{s}' for pn in ('old', 'new') for pth in ('refeed', 'kvonly') for s in ('own', 'oth')] + ['ref_evq', 'ref_ev1', 'ref_ev2']
P(f'## 表 3 LVBench {m} 题（{len(vr)} 个视频，遮掉细节库与最近窗口，只读证据块）：答对数（正确率 %）'); P('')
P('| 读法 | ' + ' | '.join(f'{g}（{int(x.sum())}）' for g, x in GR) + ' |'); P('|---|' + '---|' * len(GR))
for k in KL_: P(f'| {NML[k]} | ' + ' | '.join(cnt(RT[k], x) for _, x in GR) + ' |')
P('')
PRL = [('kvonly_new_own', 'kvonly_old_own'), ('kvonly_new_own', 'refeed_old_own'), ('refeed_new_own', 'refeed_old_own'), ('kvonly_new_own', 'qonly'),
       ('refeed_old_own', 'refeed_old_oth'), ('kvonly_old_own', 'kvonly_old_oth'), ('refeed_new_own', 'refeed_new_oth'), ('kvonly_new_own', 'kvonly_new_oth')]
GP = GR[:6]
P('## 表 4 LVBench 配对差（题数，95% 视频自助 10,000 次）'); P('')
P('| 比较 | ' + ' | '.join(f'{g}（{int(x.sum())}）' for g, x in GP) + ' |'); P('|---|' + '---|' * len(GP))
for a, b in PRL: P(f'| {NML[a]} − {NML[b]} | ' + ' | '.join(boot(RT[a] - RT[b], x, vid) for _, x in GP) + ' |')
P('')
kn = int(RT['kvonly_new_own'].sum()); P(f"- 预先定的读法：新投影层只留 K/V、本视频 = {kn}；" + ('≥ 125，保留只存 K/V 的设计' if kn >= 125 else ('≤ 110，改为存向量 / 软 token、答题时重新放入' if kn <= 110 else '在 111–124 之间，预先未定')))
P(f"- 新投影层直接放 − 旧投影层直接放（LVBench 全部）：{int(RT['refeed_new_own'].sum()) - int(RT['refeed_old_own'].sum()):+d}；NExT-QA：{int(RN['refeed_new_own'].sum()) - int(RN['refeed_old_own'].sum()):+d}")
P(f"- LVBench GPU 计时 {sum(v['sec'] for v in vr) / 3600:.2f} 小时；" + ', '.join(sorted(set(v['gpu'] for v in vr))))
open(f'{D}/an97_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
