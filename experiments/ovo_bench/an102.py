"""ovo-102: bounded memory vs full KV on Qwen3.5-0.8B (results/r102), with 2B (results/r100) and 9B (results/r65/an65_perq.csv) alongside.
Video length = stream length up to the last question of the video (nC seconds), as ovo-100. -> results/r102/an102_out.md"""
import json, glob, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; L = []; P = L.append; rng = np.random.default_rng(102)
def lvb(D):
    rows = [json.loads(l) for f in sorted(glob.glob(f'{B}/{D}/s1lvb/*.jsonl')) for l in open(f)]; rows = [r for r in rows if r['kind'] == 'q']
    return {int(r['id']): dict(video=r['video'], nC=r['nC'], **{k: float(np.argmax(v) == r['gt']) for k, v in r['lg'].items()}) for r in rows}
M = {'0.8B': lvb('results/r102'), '2B': lvb('results/r100')}
ids = sorted(M['2B']); assert sorted(M['0.8B']) == ids and len(ids) == 314, len(M['0.8B'])
G = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id')
M['9B'] = {i: dict(video=M['2B'][i]['video'], nC=M['2B'][i]['nC'], full=float(G.loc[i, 'strict'] or G.loc[i, 'bothright']), b1=float(G.loc[i, 'reverse'] or G.loc[i, 'bothright'])) for i in ids}
vid = np.array([M['2B'][i]['video'] for i in ids]); mins = np.array([M['2B'][i]['nC'] / 60 for i in ids])
def A(m, k): return np.array([M[m][i].get(k, np.nan) for i in ids])
def boot(d, m):
    vv = sorted(set(vid[m])); ix = {v: np.where((vid == v) & m)[0] for v in vv}; e = d[m].sum()
    bs = [sum(d[ix[vv[k]]].sum() for k in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
GR = [('全部', np.ones(len(ids), bool)), ('视频 ≤ 39 分钟', mins <= 39), ('视频 > 39 分钟', mins > 39)]
NM = {'full': '全部 KV', 'perhead': '每头保留（6 个全注意力层都存，8,192/层）', 'b1': 'B1 类（前 3 个全注意力层存长期细节，后 3 层只留前缀和最近窗口）', 'qonly': '只给问题'}
P(f'## 表 1 LVBench 20 个视频 314 题：答对数'); P('')
P('| 模型 | 读法 | ' + ' | '.join(f'{g}（{int(m.sum())} 题）' for g, m in GR) + ' |'); P('|---|---|' + '---|' * len(GR))
for mdl in ('0.8B', '2B', '9B'):
    for k in ('full', 'perhead', 'b1', 'qonly'):
        a = A(mdl, k)
        if np.isnan(a).all(): continue
        P(f'| {mdl} | {NM[k]} | ' + ' | '.join(f'{a[m].sum():.0f}' for _, m in GR) + ' |')
P(''); P('## 表 2 全部 KV − B1 类（题数，95% 按视频自助 10,000 次），以及每视频 (全部 KV − B1 类)/题数 与视频长度的 Spearman'); P('')
P('| 模型 | ' + ' | '.join(g for g, _ in GR) + ' | Spearman（20 个视频） | 每头保留 − B1 类（全部） |'); P('|---|' + '---|' * (len(GR) + 2))
vv = sorted(set(vid)); vl = np.array([mins[vid == v][0] for v in vv])
for mdl in ('0.8B', '2B', '9B'):
    d = A(mdl, 'full') - A(mdl, 'b1'); pv = np.array([d[vid == v].mean() for v in vv]); rho, p = spearmanr(pv, vl)
    ph = A(mdl, 'perhead'); ex = boot(ph - A(mdl, 'b1'), np.ones(len(ids), bool)) if not np.isnan(ph).all() else '—'
    P(f'| {mdl} | ' + ' | '.join(boot(d, m) for _, m in GR) + f' | ρ = {rho:+.2f}（p = {p:.3f}） | {ex} |')
P(''); P(f'视频长度：≤ 39 分钟 {int((vl <= 39).sum())} 个视频，> 39 分钟 {int((vl > 39).sum())} 个视频；长度 = 该视频最后一个问题时刻的秒数 / 60。')
P(''); P('## 表 3 0.8B 与 2B 逐题对照（全部 KV / B1 类）'); P('')
for k in ('full', 'b1'):
    a, b = A('0.8B', k), A('2B', k); P(f"- {NM[k].split('（')[0]}：两者都对 {int(((a == 1) & (b == 1)).sum())}，只有 0.8B 对 {int(((a == 1) & (b == 0)).sum())}，只有 2B 对 {int(((a == 0) & (b == 1)).sum())}，都错 {int(((a == 0) & (b == 0)).sum())}")
for mdl in ('0.8B',):
    a, b = A(mdl, 'full'), A(mdl, 'b1'); P(f"- {mdl} 全部 KV 与 B1 类：都对 {int(((a == 1) & (b == 1)).sum())}，只有全部 KV 对 {int(((a == 1) & (b == 0)).sum())}，只有 B1 类对 {int(((a == 0) & (b == 1)).sum())}，都错 {int(((a == 0) & (b == 0)).sum())}")
s9 = np.array([bool(G.loc[i, 'strict']) for i in ids]); b9 = np.array([bool(G.loc[i, 'bothright']) for i in ids])
P(f"- 9B 上全部记住对、有界错的 {int(s9.sum())} 题：0.8B 全部 KV {A('0.8B', 'full')[s9].sum():.0f} / B1 类 {A('0.8B', 'b1')[s9].sum():.0f}；9B 上两者都对的 {int(b9.sum())} 题：0.8B 全部 KV {A('0.8B', 'full')[b9].sum():.0f} / B1 类 {A('0.8B', 'b1')[b9].sum():.0f}")
vr = [json.loads(l) for f in sorted(glob.glob(f'{B}/results/r102/s1lvb/*.jsonl')) for l in open(f)]; vr = [r for r in vr if r['kind'] == 'video']
P(f"- 0.8B 每视频平均秒数：" + ', '.join(f"{k} {np.mean([v['sec'][k] for v in vr]):.0f}" for k in vr[0]['sec']) + f"；显存峰值 {max(v['gb_peak'] for v in vr)} GB；{', '.join(sorted(set(v['gpu'] for v in vr)))}；预算超出最大值 " + str(max(x['budget']['over_base_max'] for v in vr for x in v['info'].values())))
P('')
def lt(D):
    J = [json.load(open(f)) for f in sorted(glob.glob(f'{B}/{D}/cache/*.json')) if '_' not in f.split('/')[-1]]; J = [j for j in J if j['split'] == 'heldout']
    if not J: return None
    out = {'n': sum(len(j['gt']) for j in J), 'streams': len(J)}
    for k in ['teacher'] + sorted(k for k in J[0]['res'] if k != 'teacher'):
        out[k] = int(sum(float(np.argmax(x) == g) for j in J for x, g in zip((j['res'][k] if k == 'teacher' else j['res'][k]['lg']), j['gt'])))
    sid = np.array([j['stream'] for j in J for _ in j['gt']])
    def bt(k):
        d = np.array([float(np.argmax(x) == g) for j in J for x, g in zip(j['res']['teacher'], j['gt'])]) - np.array([float(np.argmax(x) == g) for j in J for x, g in zip(j['res'][k]['lg'], j['gt'])])
        vv_ = sorted(set(sid)); ix = {v: np.where(sid == v)[0] for v in vv_}; bs = [sum(d[ix[vv_[q]]].sum() for q in rng.integers(0, len(vv_), len(vv_))) for _ in range(10000)]
        return f'{d.sum():+.0f} [{np.percentile(bs, 2.5):+.0f}, {np.percentile(bs, 97.5):+.0f}]'
    out['ci'] = {k: bt(k) for k in J[0]['res'] if k != 'teacher'}; return out
P('## 表 4 长训练流留出 20 条（55 分钟左右）400 题：答对数'); P('')
P('| 模型 | 教师：全部 KV | 每头保留 8K | B1 类 8K | 教师 − 每头保留 | 教师 − B1 类 |'); P('|---|---|---|---|---|---|')
for mdl, D in (('0.8B', 'results/r102'), ('2B', 'results/r100')):
    o = lt(D)
    if o: P(f"| {mdl}（{o['n']} 题） | {o['teacher']} | {o.get('perhead_b8192', '—')} | {o.get('b1_b8192', '—')} | {o['ci'].get('perhead_b8192', '—')} | {o['ci'].get('b1_b8192', '—')} |")
P('| 9B（ovo-99 阶段 1，报告数） | 232 | — | 226 | — | +6 |')
open(f'{B}/results/r102/an102_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
