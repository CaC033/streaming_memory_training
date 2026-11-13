"""ovo-92 analysis: results/r92/v -> results/r92/an92_out.md. References (other jobs): full KV and store A = lvb_main + lvb_topup 'main'
reading (later rows override, as an66.py); ovo-70 B1 = results/r70/an70_perq.csv c_B1; groups = results/r66/groups54.csv (ovo-54)."""
import json, glob, os, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r92'
rows, vr = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vr).append(r)
def ref(cond):
    out = {}
    for d in ('lvb_main', 'lvb_topup'):
        for f in sorted(glob.glob(f'{B}/results/{d}/{cond}_use_b0_M8192_p*.jsonl')):
            for l in open(f):
                r = json.loads(l)
                if r.get('kind') == 'q' and r['reading'] == 'main': out[int(r['id'])] = int(r['correct'])
    return out
RF, RA = ref('full'), ref('store'); B1 = pd.read_csv(f'{B}/results/r70/an70_perq.csv').set_index('id')['c_B1'].to_dict()
G54 = pd.read_csv(f'{B}/results/r66/groups54.csv').set_index('id')['n54_group'].to_dict()
T = pd.DataFrame([dict(id=int(r['id']), video=r['video'], task=r['task'], nC=r['nC'], **{f'c_{k}': int(np.argmax(v) == r['gt']) for k, v in r['lg'].items()}) for r in rows]).sort_values('id').reset_index(drop=True)
T['c_full'] = T.id.map(RF); T['c_storeA'] = T.id.map(RA); T['c_B1'] = T.id.map(B1); T['grp'] = T.id.map(G54)
COLS = [('c_full', '全 KV（参考，另一作业：lvb_main/lvb_topup）'), ('c_storeA', '细节库 A（参考，另一作业）'), ('c_B1', 'ovo-70 B1（参考，另一作业）'),
        ('c_none', '本作业：不读片段（切出的流）'), ('c_trained_own', '本作业：训练后的本视频片段'), ('c_trained_other', '本作业：训练后的别的视频片段'),
        ('c_untrained_own_off3', '本作业：未训练 ovo-85 本视频片段，logit −3（ovo-89 读法）')]
L = []; P = L.append
P(f'视频 {T.video.nunique()}，题 {len(T)}；全 KV 参考覆盖 {int(T.c_full.notna().sum())} 题，细节库 A 参考覆盖 {int(T.c_storeA.notna().sum())} 题，ovo-70 B1 覆盖 {int(T.c_B1.notna().sum())} 题'); P('')
mins = T.nC / 60.0
BR = [('全部', np.ones(len(T), bool))] + [(t, (T.task == t).values) for t in sorted(T.task.unique())] + \
     [('视频 <40 分钟', (mins < 40).values), ('视频 40–50 分钟', ((mins >= 40) & (mins < 50)).values), ('视频 50–70 分钟', ((mins >= 50) & (mins < 70)).values), ('视频 >70 分钟', (mins >= 70).values)] + \
     [('两者都对（全 KV 对、有界对）', (T.grp == 'right').values), ('全 KV 对、有界错', (T.grp == 'strict_lost').values), ('有界对、全 KV 错', (T.grp == 'reverse').values),
      ('两者都错', (T.grp == 'other').values), ('宽口径才算丢失', (T.grp == 'wide_only').values)]
P('## 表 1 答对数 / 题数（正确率 %）'); P('')
P('| 题组 | 视频数 | ' + ' | '.join(n for _, n in COLS) + ' |'); P('|---|---|' + '---|' * len(COLS))
for nm, m in BR:
    cells = []
    for c, _ in COLS:
        x = T[c][m]; ok = x.notna(); cells.append(f'{int(x[ok].sum())} / {int(ok.sum())}（{100 * x[ok].mean():.1f}）' if ok.any() else '—')
    P(f'| {nm}（{int(m.sum())} 题） | {T.video[m].nunique()} | ' + ' | '.join(cells) + ' |')
rng = np.random.default_rng(92); vid = T.video.values
def boot(d, mask):
    vv = sorted(set(vid[mask])); ix = {v: np.where((vid == v) & mask)[0] for v in vv}; e = d[mask].sum()
    bs = [sum(d[ix[vv[j]]].sum() for j in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]（{int((d[mask] > 0).sum())}·{int((d[mask] < 0).sum())}）'
P(''); P('## 表 2 本作业内的配对差（题数，95% 视频自助 10,000 次；括号内 只前者对·只后者对）'); P('')
PR = [('c_trained_own', 'c_none', '训练后本视频片段 − 不读'), ('c_trained_own', 'c_trained_other', '训练后本视频片段 − 别的视频片段'), ('c_untrained_own_off3', 'c_none', 'ovo-89 读法 − 不读')]
SUB = [BR[0]] + [b for b in BR if b[0].startswith('视频')] + [b for b in BR if '全 KV' in b[0] or '两者' in b[0]]
P('| 比较 | ' + ' | '.join(f'{n}（{int(m.sum())}）' for n, m in SUB) + ' |'); P('|---|' + '---|' * len(SUB))
for a, b, nm in PR:
    d = (T[a] - T[b]).values.astype(float); P(f'| {nm} | ' + ' | '.join(boot(d, m) for _, m in SUB) + ' |')
P(''); I = [v['info'] for v in vr]
P(f"- 预算：逐块'流+片段−底座'最大值 {max(x['budget']['over_base_max'] for x in I)}；每视频块数 {np.mean([x['ntiles'] for x in I]):.1f}，结束时每层片段条目 {np.mean([x['seg_entries_end'] for x in I]):.0f}")
P(f"- GPU 计时合计（视觉+流+读）{sum(sum(v['sec'].values()) for v in vr) / 3600:.2f} 小时；峰值显存最大 {max(v['gb_peak'] for v in vr)} GB；" + ', '.join(sorted(set(v['gpu'] for v in vr))))
open(f'{D}/an92_out.md', 'w').write('\n'.join(L) + '\n'); T.to_csv(f'{D}/an92_perq.csv', index=False); print('\n'.join(L))
