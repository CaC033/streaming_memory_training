"""ovo-142 analysis: prints the summary tables (copied into the report as is). Reads results/r142/{last,Q,QO}/probe.json + ranks.json and
results/r131/probe.json (ovo-131, same probe at the answer position, earlier job). Paired: per-question P1 top-1 hit, variant - last,
bootstrap over videos (val: the question's stem; LVBench: video), 10,000 resamples, seed 0."""
import json, os, numpy as np
B = os.path.dirname(os.path.abspath(__file__)); R = f'{B}/results/r142'; VARS = ('last', 'Q', 'QO'); VN = dict(last='答题位置（last）', Q='问题文字各词平均（Q）', QO='问题 + 选项各词平均（QO）')
PJ = {v: json.load(open(f'{R}/{v}/probe.json')) for v in VARS}; RK = {v: json.load(open(f'{R}/{v}/ranks.json')) for v in VARS}; O131 = json.load(open(f'{B}/results/r131/probe.json'))
def row(pj, key):
    m = [r for r in pj['rows'] if r['name'].startswith(key)]; return m[0] if m else None
KEYS = [('P1 查询侧满秩映射，键不动：6 层相加，组内取平均', 'P1 问题侧可学映射（6 层相加，组内平均）'), ('P1 冻结的查询（W = 0，不训练），6 层相加，组内取平均', '冻结查询不训练（组内平均）'),
        ('P1 冻结的查询（W = 0，不训练），6 层相加，组内取最大', '冻结查询不训练（组内最大）'), ('P1 查询侧满秩映射：6 层相加，组内取最大', 'P1 可学映射（组内最大）'),
        ('P2 两侧都可学：6 层相加，组的平均键', 'P2 两侧都可学（平均键）'), ('P2 两侧都可学：6 层相加，10 个条目拼接', 'P2 两侧都可学（10 条拼接）'),
        ('P0 只用位置', 'P0 只看位置'), ('P3 不经过 Qwen', 'P3 WeMM 双线性'), ('P3 WeMM 余弦', 'P3 WeMM 余弦（不训练）')]
f3 = lambda r, s: f"{r[s]['top1']:.3f}" if r else '–'
print('## 表 1  证据组排第一的比例（前 1）：训练题拟合 / 留出 205 / 验证 209 / LVBench 293')
print('| 打分器 | ' + ' | '.join(VN[v] for v in VARS) + ' | ovo-131（答题位置，旧作业） |'); print('|---|' + '---|' * (len(VARS) + 1))
for k, nm in KEYS:
    cells = [' / '.join(f3(row(PJ[v], k), s) for s in ('fit', 'sel', 'val', 'lvb')) for v in VARS] + [' / '.join(f3(row(O131, k), s) for s in ('fit', 'sel', 'val', 'lvb'))]
    print(f'| {nm} | ' + ' | '.join(cells) + ' |')
r0 = PJ['last']['rows'][0]; print(f"| 随机排序 | {r0['fit']['chance']:.3f} / {r0['sel']['chance']:.3f} / {r0['val']['chance']:.3f} / {r0['lvb']['chance']:.3f}（题数 {r0['fit']['n']} / {r0['sel']['n']} / {r0['val']['n']} / {r0['lvb']['n']}） | | | |")
print(); print('## 表 2  P1（6 层相加，组内平均）LVBench 前 3 / 平均倒数排名，及选中的超参')
print('| 查询 | LVBench 前 3 | LVBench 平均倒数排名 | 验证 前 3 | 验证 平均倒数排名 | 学习率 / 权重衰减 / 轮数 |'); print('|---|---|---|---|---|---|')
for v in VARS:
    r = row(PJ[v], KEYS[0][0]); print(f"| {VN[v]} | {r['lvb']['top3']:.3f} | {r['lvb']['mrr']:.3f} | {r['val']['top3']:.3f} | {r['val']['mrr']:.3f} | {r['hp']['lr']} / {r['hp']['wd']} / {r['hp']['epochs']} |")
print(); print('## 表 3  配对：每题 P1 前 1 命中，与答题位置比（同一作业）；按视频自助 95% 区间')
print('| 打分器 | 测试集 | 比较 | 前 1 命中题数（新 / 答题位置） | 差（题） | 差（比例） | 95% 区间（比例） | 只有新的对 / 只有答题位置对 |'); print('|---|---|---|---|---|---|---|---|')
rng = np.random.default_rng(0)
for sc in ('P1', 'P2'):
    for s in ('lvb', 'val'):
        qs = RK['last']['qs'][s]; assert all(RK[v]['qs'][s] == qs for v in VARS); vid = np.array([q['stem'] for q in qs]); uv = np.unique(vid); ix = [np.where(vid == u)[0] for u in uv]
        hl = np.array(RK['last'][sc][s]) == 1
        for v in ('Q', 'QO'):
            hv = np.array(RK[v][sc][s]) == 1; d = hv.astype(float) - hl; bs = []
            for _ in range(10000):
                pick = rng.integers(0, len(uv), len(uv)); ii = np.concatenate([ix[p] for p in pick]); bs.append(d[ii].mean())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"| {sc} | {'LVBench 293' if s == 'lvb' else '验证 209'} | {v} − 答题位置 | {int(hv.sum())} / {int(hl.sum())} | {int(hv.sum() - hl.sum()):+d} | {d.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | {int((hv & ~hl).sum())} / {int((hl & ~hv).sum())} |")
print(); print('## 表 4  P1 / P2 只用单层：LVBench 前 1（验证前 1）')
LN = [3, 7, 11, 15, 19, 23]; print('| 层 | ' + ' | '.join(f'P1 {VN[v]}' for v in VARS) + ' | ' + ' | '.join(f'P2 {VN[v]}' for v in VARS) + ' |'); print('|---|' + '---|' * 6)
for l in LN:
    c1 = [row(PJ[v], f'P1 只用第 {l} 层') for v in VARS]; c2 = [row(PJ[v], f'P2 只用第 {l} 层') for v in VARS]
    print(f'| {l} | ' + ' | '.join(f"{r['lvb']['top1']:.3f}（{r['val']['top1']:.3f}）" if r else '–' for r in c1 + c2) + ' |')
print(); print('## 表 5  训练题用量曲线：P1 训练 / 验证 / LVBench 前 1')
print('| 用多少训练题 | ' + ' | '.join(VN[v] for v in VARS) + ' |'); print('|---|---|---|---|')
for k in range(len(PJ['last']['curve'])):
    print(f"| {int(PJ['last']['curve'][k]['frac'] * 100)}%（{PJ['last']['curve'][k]['n']} 题） | " + ' | '.join(f"{PJ[v]['curve'][k]['P1']['fit']['top1']:.3f} / {PJ[v]['curve'][k]['P1']['val']['top1']:.3f} / {PJ[v]['curve'][k]['P1']['lvb']['top1']:.3f}" if k < len(PJ[v]['curve']) else '–' for v in VARS) + ' |')
print(); best = max(('Q', 'QO'), key=lambda v: row(PJ[v], KEYS[0][0])['lvb']['top1']); bt = row(PJ[best], KEYS[0][0])['lvb']['top1']; p0 = row(PJ[best], 'P0 只用位置')['lvb']['top1']
lab = '可以做第三阶段' if (bt >= 0.15 and bt > p0) else ('线索' if bt > 0.10 else '冻结问题表示分不出片段，第三阶段问题侧适配器没基础')
print(f"写定读法：P1 LVBench 前 1 较好的是 {best} = {bt:.3f}（Q {row(PJ['Q'], KEYS[0][0])['lvb']['top1']:.3f}，QO {row(PJ['QO'], KEYS[0][0])['lvb']['top1']:.3f}；只看位置 {p0:.3f}）→ 标签“{lab}”")
TC = json.load(open(f'{R}/tok_checks.json')); print('核对：', json.dumps({k: TC[k] for k in TC if k not in ('examples', 'HRT', 'HR_last')}, ensure_ascii=False))
print('用时：', {v: PJ[v]['sec_total'] for v in VARS}, '时间上限没跑的项：', {v: PJ[v]['skipped'] for v in VARS}, '作业', PJ['last']['job'], PJ['last']['gpu'])
