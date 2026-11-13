"""ovo-103 analysis -> results/r103/an103_out.md. Counts = questions right (argmax of 4 letter scores == gt).
Paired differences: 95% bootstrap over videos (10,000). Length = stream length up to the video's last question (nC s) / 60."""
import json, glob, os, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; L = []; P = L.append; rng = np.random.default_rng(103)
def load(d):
    R = {}
    for f in sorted(glob.glob(f'{B}/{d}/*.jsonl')):
        for l in open(f):
            r = json.loads(l)
            if r['kind'] == 'q': R[int(r['id'])] = r
    return R
M = {'2B': {**{}, 'old': load('results/r100/s1lvb'), 'new': load('results/r103/e3/Qwen3.5-2B')}, '0.8B': {'old': load('results/r102/s1lvb'), 'new': load('results/r103/e3/Qwen3.5-0.8B')}}
ids = sorted(M['2B']['old']); assert len(ids) == 314
vid = np.array([M['2B']['old'][i]['video'] for i in ids]); mins = np.array([M['2B']['old'][i]['nC'] / 60 for i in ids]); gt = np.array([M['2B']['old'][i]['gt'] for i in ids])
def R(m, k):
    src = M[m]['new'] if k in ('early', 'full_new', 'b1_new') else M[m]['old']; kk = {'full_new': 'full', 'b1_new': 'b1'}.get(k, k)
    return np.array([float(np.argmax(src[i]['lg'][kk]) == src[i]['gt']) if (i in src and kk in src[i]['lg']) else np.nan for i in ids])
def boot(d, m):
    vv = sorted(set(vid[m])); ix = {v: np.where((vid == v) & m)[0] for v in vv}; e = d[m].sum()
    bs = [sum(d[ix[vv[k]]].sum() for k in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
GR = [('全部', np.ones(len(ids), bool)), ('视频 ≤ 39 分钟', mins <= 39), ('视频 > 39 分钟', mins > 39)]
NM = {'full_new': '全部 KV（本次同一作业）', 'b1_new': 'B1 类（本次同一作业）', 'full': '全部 KV（ovo-100/102 原跑）', 'b1': 'B1 类（ovo-100/102 原跑）', 'early': '前 3 层全留（本次同一作业）', 'perhead': '每头保留（6 层都存）', 'qonly': '只给问题'}
nnew = {m: len(M[m]['new']) for m in M}; P(f'题数：2B 新跑 {nnew["2B"]}，0.8B 新跑 {nnew["0.8B"]}（全部 KV、B1 类、每头保留、只给问题取自 ovo-100 / ovo-102）'); P('')
P('## 表 1 LVBench 20 个视频 314 题：答对数'); P('')
P('| 模型 | 读法 | ' + ' | '.join(f'{g}（{int(m.sum())} 题）' for g, m in GR) + ' |'); P('|---|---|' + '---|' * len(GR))
for mdl in ('2B', '0.8B'):
    for k in ('full_new', 'early', 'b1_new', 'full', 'b1', 'perhead', 'qonly'):
        a = R(mdl, k)
        if np.isnan(a).all(): continue
        P(f'| {mdl} | {NM[k]} | ' + ' | '.join(f'{np.nansum(a[m]):.0f}' for _, m in GR) + ' |')
P(''); P('## 表 2 配对差（题数，95% 按视频自助）'); P('')
P('| 模型 | 比较 | ' + ' | '.join(g for g, _ in GR) + ' |'); P('|---|---|' + '---|' * len(GR))
for mdl in ('2B', '0.8B'):
    for a, b in (('early', 'full_new'), ('early', 'b1_new'), ('full_new', 'b1_new'), ('full_new', 'full'), ('b1_new', 'b1')):
        P(f"| {mdl} | {NM[a]} − {NM[b]} | " + ' | '.join(boot(R(mdl, a) - R(mdl, b), m) for _, m in GR) + ' |')
P(''); P('## 表 3 逐题重叠'); P('')
for mdl in ('2B', '0.8B'):
    f, e, b = R(mdl, 'full_new'), R(mdl, 'early'), R(mdl, 'b1_new')
    for x, y, nx, ny in ((e, f, '前 3 层全留', '全部 KV'), (e, b, '前 3 层全留', 'B1 类')):
        P(f'- {mdl} {nx} vs {ny}：都对 {int(((x == 1) & (y == 1)).sum())}，只有{nx}对 {int(((x == 1) & (y == 0)).sum())}，只有{ny}对 {int(((x == 0) & (y == 1)).sum())}，都错 {int(((x == 0) & (y == 0)).sum())}')
    g1 = (b == 1) & (f == 0); g2 = (f == 1) & (b == 0)
    P(f'- {mdl}：B1 类对、全部 KV 错的 {int(g1.sum())} 题里，前 3 层全留答对 {int(e[g1].sum())}；全部 KV 对、B1 类错的 {int(g2.sum())} 题里，前 3 层全留答对 {int(e[g2].sum())}')
P('')
for mdl in ('2B', '0.8B'):
    V = [json.loads(l) for f in glob.glob(f'{B}/results/r103/e3/Qwen3.5-{mdl}/*.jsonl') for l in open(f)]; V = [r for r in V if r['kind'] == 'video']
    if V: P(f"- {mdl} 前 3 层全留：每视频平均 {np.mean([v['sec']['early'] for v in V]):.0f} 秒，显存峰值 {max(v['gb_peak'] for v in V)} GB，GPU {', '.join(sorted(set(v['gpu'] for v in V)))}，最长视频每层条数 {max(V, key=lambda v: v['nC'])['info']['early']['entries']}")
F = load('results/r103/fp32')
if F:
    P(''); P('## 表 4 2B 全部 KV：ovo-100 原跑 / 同一作业默认实现重跑 / fp32 显式注意力（默认 = 编码 flash_attention_2 bf16，答题 SDPA bf16）'); P('')
    P('| 视频 | 长度（分钟） | 题数 | 原跑答对 | 重跑答对 | fp32 答对 | 原跑与重跑选项不同 | 重跑与 fp32 选项不同 | 字母分最大绝对差 原跑-重跑 | 重跑-fp32 |'); P('|---|---|---|---|---|---|---|---|---|---|')
    O = M['2B']['old']; tot = np.zeros(6)
    for v in sorted(set(F[i]['video'] for i in F), key=lambda v: F[[i for i in F if F[i]['video'] == v][0]]['nC']):
        q = sorted(i for i in F if F[i]['video'] == v); a = np.array([O[i]['lg']['full'] for i in q]); r_ = np.array([F[i]['lg']['full_rerun'] for i in q]); b = np.array([F[i]['lg']['full_fp32'] for i in q]); g = np.array([O[i]['gt'] for i in q])
        row = [len(q), (a.argmax(1) == g).sum(), (r_.argmax(1) == g).sum(), (b.argmax(1) == g).sum(), (a.argmax(1) != r_.argmax(1)).sum(), (r_.argmax(1) != b.argmax(1)).sum()]; tot += row
        P(f"| {v} | {F[q[0]]['nC'] / 60:.1f} | " + ' | '.join(str(int(x)) for x in row) + f' | {np.abs(a - r_).max():.3f} | {np.abs(r_ - b).max():.3f} |')
    P('| 合计 | | ' + ' | '.join(str(int(x)) for x in tot) + ' | | |')
P('')
for mdl in ('2B', '0.8B'):
    N2 = M[mdl]['new']
    for k in ('full', 'b1'):
        q = [i for i in ids if i in N2]; a = np.array([M[mdl]['old'][i]['lg'][k] for i in q]); r_ = np.array([N2[i]['lg'][k] for i in q])
        if len(q): P(f'- {mdl} {k} 原跑与本次重跑（{len(q)} 题）：选项不同 {int((a.argmax(1) != r_.argmax(1)).sum())} 题，字母分最大绝对差 {np.abs(a - r_).max():.3f}，平均 {np.abs(a - r_).mean():.4f}')
os.makedirs(f'{B}/results/r103', exist_ok=True); open(f'{B}/results/r103/an103_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
