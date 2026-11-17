"""ovo-143 analysis: prints the tables the report copies. Inputs results/r143/{new,old,oldsub}/{last,Q,QO}/{probe.json,ranks.json}."""
import json, os, random, collections, numpy as np
R = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r143'; TSS = ('new', 'old', 'oldsub'); VS = ('last', 'Q', 'QO')
QN = dict(last='答题位置', Q='问题词平均 Q', QO='问题+选项词平均 QO'); TN = dict(new='新题（单个长视频）', old='旧题全量', oldsub='旧题抽到同题数')
P1N = 'P1 查询侧满秩映射，键不动：6 层相加，组内取平均'; P0N = 'P0 只用位置（不看问题也不看键）'
SRCD = {}
def ld(ts, v, f):
    p = f'{R}/{ts}/{v}/{f}'
    if ts == 'old' and not os.path.exists(p): p = f'{R}/../r142/{v}/{f}'; SRCD['old'] = 'results/r142（ovo-142 作业 35271746，跨作业）'
    return json.load(open(p)) if os.path.exists(p) else None
PB = {(t, v): ld(t, v, 'probe.json') for t in TSS for v in VS}; RK = {(t, v): ld(t, v, 'ranks.json') for t in TSS for v in VS}
def row(t, v, name):
    pb = PB[(t, v)]
    if pb is None: return None
    r = [x for x in pb['rows'] if x['name'] == name]; return r[0] if r else None
print('## 数据'); pn = PB[('new', 'last')]; print('old source', SRCD.get('old', 'results/r143/old（同作业）'))
if pn: print('new train_data', json.dumps(pn['train_data'], ensure_ascii=False)); print('new n', pn['n'], 'skipped', pn['skipped_full_evidence'])
for t in ('old', 'oldsub'):
    if PB[(t, 'last')]: print(t, 'n', PB[(t, 'last')]['n'], 'gpu', PB[(t, 'last')]['gpu'], 'oldsub_from', PB[(t, 'last')].get('oldsub_from'))
print('\n## 表 1 前 1 命中率（证据组排第一的比例）')
print('| 训练题 | 打分器 | 查询 | LVBench（293） | VideoMarathon 验证（209） | 本训练集留出题 | 拟合题 |'); print('|---|---|---|---|---|---|---|')
for t in TSS:
    for v in VS:
        for nm, lab in ((P0N, 'P0 只看位置'), (P1N, 'P1')):
            r = row(t, v, nm)
            if r is None or (lab.startswith('P0') and v != 'last'): continue
            print(f"| {TN[t]} | {lab} | {QN[v] if lab == 'P1' else '–'} | {r['lvb']['top1']:.3f} | {r['val']['top1']:.3f} | {r['sel']['top1']:.3f}（{r['sel']['n']} 题） | {r['fit']['top1']:.3f}（{r['fit']['n']} 题） |")
r = row('new', 'last', P0N)
if r: print(f"| 随机排序 | – | – | {r['lvb']['chance']:.3f} | {r['val']['chance']:.3f} | 新 {r['sel']['chance']:.3f} | 新 {r['fit']['chance']:.3f} |")
r = row('old', 'last', P0N)
if r: print(f"| 随机排序（旧） | – | – | {r['lvb']['chance']:.3f} | {r['val']['chance']:.3f} | 旧 {r['sel']['chance']:.3f} | 旧 {r['fit']['chance']:.3f} |")
print('\n## 表 2 P1 超参与前 3 / MRR')
for t in TSS:
    for v in VS:
        r = row(t, v, P1N)
        if r: print(t, v, 'hp', r['hp'], 'lvb', r['lvb'], 'val', r['val']['top3'], r['val']['mrr'], 'sel', r['sel']['top3'], r['sel']['mrr'])
def boot(stems, d, B_=2000, seed=143):
    us = sorted(set(stems)); ix = collections.defaultdict(list)
    for i, s in enumerate(stems): ix[s].append(i)
    rng = random.Random(seed); out = []
    for _ in range(B_):
        smp = [rng.choice(us) for _ in us]; jj = [j for s in smp for j in ix[s]]; out.append(float(np.mean([d[j] for j in jj])))
    return np.percentile(out, [2.5, 97.5])
print('\n## 表 3 LVBench 逐题配对：新题 P1 − 旧题 P1（同查询），按视频 bootstrap 95% 区间')
print('| 查询 | 对照 | 新题对 | 对照对 | 都对 | 只新对 | 只对照对 | 差（题） | 差（比例）[95% 区间] |'); print('|---|---|---|---|---|---|---|---|---|')
for v in VS:
    a = RK[('new', v)]
    for t in ('old', 'oldsub'):
        b = RK[(t, v)]
        if a is None or b is None: continue
        ky = lambda q: (q['stem'], q['ng'], q['npos']); assert [ky(q) for q in a['qs']['lvb']] == [ky(q) for q in b['qs']['lvb']]
        ha = np.array([int(x == 1) for x in a['P1']['lvb']]); hb = np.array([int(x == 1) for x in b['P1']['lvb']]); st = [q['stem'] for q in a['qs']['lvb']]; d = ha - hb; lo, hi = boot(st, d)
        print(f"| {QN[v]} | {TN[t]} | {ha.sum()} | {hb.sum()} | {int((ha & hb).sum())} | {int((ha & (1 - hb)).sum())} | {int(((1 - ha) & hb).sum())} | {int(d.sum()):+d} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] |")
print('\n## 表 4 新数据留出题按“证据在流最后一组”拆分（前 1 命中率，P0 / P1）')
print('| 查询 | 全部 | 去掉证据在最后一组的题 | 只看证据在最后一组的题 | 通过 WeMM 歧义过滤的题 | 未通过的题 |'); print('|---|---|---|---|---|---|')
for v in VS:
    a = RK[('new', v)]
    if a is None: continue
    qs = a['qs']['sel']; L = np.array([q['last'] for q in qs]); M = np.array([q['amb'] for q in qs])
    def cell(mask):
        n = int(mask.sum())
        if n == 0: return '–'
        p0 = np.mean([a['P0']['sel'][i] == 1 for i in np.where(mask)[0]]); p1 = np.mean([a['P1']['sel'][i] == 1 for i in np.where(mask)[0]]); return f"{p0:.3f} / {p1:.3f}（{n} 题）"
    al = np.ones(len(qs), bool); print(f"| {QN[v]} | {cell(al)} | {cell(L == 0)} | {cell(L == 1)} | {cell(M == 1)} | {cell(M == 0)} |")
a = RK[('new', 'last')]
if a:
    for s_ in ('sel', 'val', 'lvb'): print('last-group share', s_, round(float(np.mean([q['last'] for q in a['qs'][s_]])), 3), 'n', len(a['qs'][s_]), 'mean groups', round(float(np.mean([q['ng'] for q in a['qs'][s_]])), 1))
print('\n## 表 5 其余打分器（前 1：LVBench / 验证 / 本训练集留出）')
for t in TSS:
    pb = PB[(t, 'last')]
    if pb is None: continue
    for r in pb['rows']:
        if r['name'] in (P1N,): continue
        print(f"| {TN[t]} | {r['name']} | {r['lvb']['top1']:.3f} | {r['val']['top1']:.3f} | {r['sel']['top1']:.3f} |")
for t in TSS:
    for v in VS:
        pb = PB[(t, v)]
        if pb: print('time', t, v, pb.get('sec_total'), pb.get('gpu'), pb.get('job'), 'skipped', pb.get('skipped'))

print('\n## 表 6 同一次训练里 P1 − P0（只看位置），逐题配对，按视频 bootstrap 95% 区间')
print('| 训练题 | 查询 | 题集 | P1 对 | P0 对 | 都对 | 只 P1 对 | 只 P0 对 | 差（题） | 差（比例）[95% 区间] |'); print('|---|---|---|---|---|---|---|---|---|---|')
for t in ('new', 'oldsub'):
    for v in VS:
        a = RK[(t, v)]
        if a is None or 'P0' not in a: continue
        for s_ in ('lvb', 'sel', 'val'):
            h1 = np.array([int(x == 1) for x in a['P1'][s_]]); h0 = np.array([int(x == 1) for x in a['P0'][s_]]); st = [q['stem'] for q in a['qs'][s_]]; d = h1 - h0; lo, hi = boot(st, d)
            print(f"| {TN[t]} | {QN[v]} | {dict(lvb='LVBench', sel='本训练集留出', val='VM 验证')[s_]} | {h1.sum()} | {h0.sum()} | {int((h1 & h0).sum())} | {int((h1 & (1 - h0)).sum())} | {int(((1 - h1) & h0).sum())} | {int(d.sum()):+d} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] |")
