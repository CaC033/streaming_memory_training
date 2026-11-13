"""ovo-85 LVBench transfer analysis (from an84.py): counts, paired diffs vs C0 and vs controls (video bootstrap 10,000), margins, groups."""
import json, glob, sys, os, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
D = sys.argv[1] if len(sys.argv) > 1 else f'{B}/results/r85/lvb'; OUT = sys.argv[2] if len(sys.argv) > 2 else D
rows, vrows = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        x = json.loads(l); (rows if x['kind'] == 'q' else vrows).append(x)
KS = ['ev', 'ctrl', 'oth', 'evsec', 'own2', 'evonly']
KZ = {'ev': '插证据段 30 秒段软 token', 'ctrl': '插同视频别的段', 'oth': '插别的视频的段', 'evsec': '插证据段逐秒平均', 'own2': '插证据段整段单向量', 'evonly': '只给证据段软 token（无视频流）'}
PZ = {'full': '全部损失', 'noce': '去掉答案交叉熵', 'distill': '只蒸馏', 'p': '投影层'}
PRE = [p for p in ['full', 'noce', 'distill', 'p'] if f'{p}_ev' in rows[0]['lg']]
C = ['C0'] + [f'{p}_{k}' for p in PRE for k in KS] + ['qonly']
NM = {'C0': '底座（不插）', 'qonly': '只给问题'}; NM.update({f'{p}_{k}': f'{PZ[p]}·{KZ[k]}' for p in PRE for k in KS})
T = pd.DataFrame([dict(id=r['id'], video=r['video'], task=r['task'], gt=r['gt'], dur=r['nC'], ev_a=min(r['ev']), ev_b=max(r['ev'])) for r in rows])
for c in C:
    lg = np.array([r['lg'][c] for r in rows]); gt = T['gt'].values
    oth = lg.copy(); oth[np.arange(len(gt)), gt] = -np.inf
    T['c_' + c] = (lg.argmax(1) == gt).astype(int); T['m_' + c] = lg[np.arange(len(gt)), gt] - oth.max(1)
G65 = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id')
for g in ('strict', 'reverse', 'bothright'): T[g] = T.id.map(G65[g]).astype(bool)
R79 = {}
for f in glob.glob(f'{B}/results/r79/v/*.jsonl'):
    for l in open(f):
        x = json.loads(l)
        if x['kind'] == 'q': R79[x['id']] = int(np.argmax(x['lg']['B8192']) == x['gt'])
assert len(R79) == 314, len(R79)
T['c_r79B0'] = T.id.map(R79)
T['toend'] = T.dur - T.ev_b
TASKS = ['event understanding', 'reasoning', 'summarization', 'temporal grounding', 'key information retrieval', 'entity recognition']
TZ = {'event understanding': '事件理解', 'reasoning': '推理', 'summarization': '概括', 'temporal grounding': '时间定位', 'key information retrieval': '关键信息', 'entity recognition': '实体识别'}
GR = [('全部', np.ones(len(T), bool)),
      ('视频 <40 分钟', T.dur.values < 2400), ('视频 40–50 分钟', (T.dur.values >= 2400) & (T.dur.values <= 3000)), ('视频 >50 分钟', T.dur.values > 3000),
      ('证据在最近 10 分钟内', T.toend.values <= 600), ('证据更早（>10 分钟）', T.toend.values > 600)] + \
     [(TZ[t], (T.task == t).values) for t in TASKS] + \
     [('全部记住对、有界错（ovo-65）', T.strict.values), ('有界对、全部记住错', T.reverse.values), ('两者都对', T.bothright.values)]
vids = sorted(T.video.unique()); vix = {v: np.where(T.video.values == v)[0] for v in vids}
rng = np.random.default_rng(85); NB = 10000; BS = [np.concatenate([vix[vids[j]] for j in rng.integers(0, len(vids), len(vids))]) for _ in range(NB)]
def boot(d, mask, kind):
    est = d[mask].sum() if kind == 'sum' else d[mask].mean(); out = []
    for ix in BS:
        mm = mask[ix]
        if not mm.any():
            if kind == 'sum': out.append(0.0)
            continue
        out.append(d[ix][mm].sum() if kind == 'sum' else d[ix][mm].mean())
    lo, hi = np.percentile(out, [2.5, 97.5]); return est, lo, hi
def fmt(e, lo, hi, k): return (f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]' if k == 'sum' else f'{e:+.3f} [{lo:+.3f}, {hi:+.3f}]')
L = []; P = lambda s='': L.append(s); SUM = {}
P(f'题数 {len(T)}，视频 {len(vids)}'); P(); P('## 各条件答对题数'); P()
P('| 题组 | 题数 | 视频数 | ' + ' | '.join(NM[c] for c in C) + ' | r79 8层平均（参考，跨作业） |'); P('|' + '---|' * (len(C) + 4))
for g, m in GR:
    if m.sum() == 0: continue
    P(f'| {g} | {m.sum()} | {len(set(T.video.values[m]))} | ' + ' | '.join(str(int(T["c_" + c].values[m].sum())) for c in C) + f' | {int(np.nansum(T.c_r79B0.values[m]))} |')
CMP = [(f'{p}_{k}', 'C0') for p in PRE for k in ('ev', 'ctrl', 'oth', 'evsec', 'own2')] + [(f'{p}_ev', f'{p}_{k}') for p in PRE for k in ('ctrl', 'oth', 'evsec')] + \
      [(f'{p}_evonly', 'qonly') for p in PRE] + [(f'{p}_ev', f'{q}_ev') for p in PRE for q in PRE if PRE.index(p) < PRE.index(q)]
CMP = [(a, b) for a, b in CMP if a in C and b in C]
P(); P('## 配对差（按视频重抽样 10,000 次，95% 区间）：答对题数差 / 分差变化（正确选项 − 最强错误选项，每题平均）'); P()
P('| 比较 | 题组 | 题数 | 答对题数差 | 分差变化 | 只前者对 / 只后者对 |'); P('|---|---|---|---|---|---|')
for a, b in CMP:
    for g, m in GR:
        if m.sum() == 0: continue
        if b != 'C0' and not (g == '全部' or g.startswith('视频') or g.startswith('证据')): continue
        d1 = (T['c_' + a] - T['c_' + b]).values.astype(float); d2 = (T['m_' + a] - T['m_' + b]).values.astype(float)
        r1 = boot(d1, m, 'sum'); r2 = boot(d2, m, 'mean'); SUM[f'{a}-{b}|{g}'] = dict(c=[round(float(u), 3) for u in r1], m=[round(float(u), 4) for u in r2])
        ca, cb = T['c_' + a].values[m], T['c_' + b].values[m]
        P(f'| {NM[a]} − {NM[b]} | {g} | {m.sum()} | {fmt(*r1, "sum")} | {fmt(*r2, "mean")} | {int(((ca == 1) & (cb == 0)).sum())} / {int(((ca == 0) & (cb == 1)).sum())} |')
P(); P('## 逐题重叠（与条件 0 比）'); P()
for a in [c for c in C if c != 'C0']:
    ca, c0 = T['c_' + a].values, T.c_C0.values
    P(f'- {NM[a]}：两者都对 {int(((ca == 1) & (c0 == 1)).sum())}，只它对 {int(((ca == 1) & (c0 == 0)).sum())}，只条件0对 {int(((ca == 0) & (c0 == 1)).sum())}，都错 {int(((ca == 0) & (c0 == 0)).sum())}')
P(); P('软 token 块数（每块 8 个）：' + '；'.join(f"{k} {dict(zip(*np.unique([r['info']['n'][k] for r in rows], return_counts=True)))}" for k in rows[0]['info']['n']))
P(f'- GPU：{dict(zip(*np.unique([vr["gpu"] for vr in vrows], return_counts=True)))}；每视频秒数合计 {sum(sum(v for k, v in vr["sec"].items()) for vr in vrows):.0f}')
os.makedirs(OUT, exist_ok=True)
open(f'{OUT}/summary.md', 'w').write('\n'.join(L) + '\n'); json.dump(SUM, open(f'{OUT}/summary.json', 'w'), ensure_ascii=False, indent=0)
T.to_csv(f'{OUT}/an85l_perq.csv', index=False)
print('\n'.join(L))

