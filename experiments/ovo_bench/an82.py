"""ovo-82 analysis: counts, paired diffs (video bootstrap 10,000), groups, flips, long-window-only questions, KV drift."""
import json, glob, sys, os, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
D = sys.argv[1] if len(sys.argv) > 1 else f'{B}/results/r82'; OUT = sys.argv[2] if len(sys.argv) > 2 else D
rows, vrows = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        x = json.loads(l); (rows if x['kind'] == 'q' else vrows).append(x)
C = [c for c in ['unl', 'flash', 'w600', 'w120', 'w30', 'w9'] if c in rows[0]['lg']]
NM = {'unl': '不限', 'flash': '不限·原内核', 'w600': '10 分钟', 'w120': '2 分钟', 'w30': '30 秒', 'w9': '9 秒'}
T = pd.DataFrame([dict(id=r['id'], video=r['video'], task=r['task'], gt=r['gt'], dur=r['dur'], ev_a=r['ev_a'], ev_b=r['ev_b']) for r in rows])
for c in C:
    lg = np.array([r['lg'][c] for r in rows]); gt = T['gt'].values; lp = lg - np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1, keepdims=True)) - lg.max(1, keepdims=True)
    oth = lg.copy(); oth[np.arange(len(gt)), gt] = -np.inf
    T['c_' + c] = (lg.argmax(1) == gt).astype(int); T['lp_' + c] = lp[np.arange(len(gt)), gt]; T['m_' + c] = lg[np.arange(len(gt)), gt] - oth.max(1)
    if c != 'unl': T['cosd_' + c] = [r['cosd'][c] for r in rows]
G65 = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id')
for g in ('strict', 'reverse', 'bothright'): T[g] = T.id.map(G65[g]).astype(bool)
T['c_F65'] = T.id.map(G65['c_F']); T['m_F65'] = T.id.map(G65['m_F'])
T['span'] = T.ev_b - T.ev_a; T['toend'] = T.dur - T.ev_b
TASKS = ['event understanding', 'reasoning', 'summarization', 'temporal grounding', 'key information retrieval', 'entity recognition']
TZ = {'event understanding': '事件理解', 'reasoning': '推理', 'summarization': '概括', 'temporal grounding': '时间定位', 'key information retrieval': '关键信息', 'entity recognition': '实体识别'}
GR = [('全部', np.ones(len(T), bool)),
      ('视频 <2,400 秒', T.dur.values < 2400), ('视频 2,400–3,000 秒', (T.dur.values >= 2400) & (T.dur.values <= 3000)), ('视频 >3,000 秒', T.dur.values > 3000),
      ('证据跨度 ≤9 秒', T.span.values <= 9), ('证据跨度 10–120 秒', (T.span.values > 9) & (T.span.values <= 120)), ('证据跨度 >120 秒', T.span.values > 120),
      ('证据离结尾 ≤10 分钟', T.toend.values <= 600), ('证据离结尾 10–30 分钟', (T.toend.values > 600) & (T.toend.values <= 1800)), ('证据离结尾 >30 分钟', T.toend.values > 1800)] + \
     [(TZ[t], (T.task == t).values) for t in TASKS] + \
     [('全部记住对、有限记忆错', T.strict.values), ('有限记忆对、全部记住错', T.reverse.values), ('两者都对', T.bothright.values)]
vids = sorted(T.video.unique()); vix = {v: np.where(T.video.values == v)[0] for v in vids}
rng = np.random.default_rng(82); NB = 10000; BS = [np.concatenate([vix[vids[j]] for j in rng.integers(0, len(vids), len(vids))]) for _ in range(NB)]
def boot(d, mask, kind):
    est = d[mask].sum() if kind == 'sum' else d[mask].mean(); out = []
    for ix in BS:
        mm = mask[ix]
        if not mm.any(): continue
        out.append(d[ix][mm].sum() if kind == 'sum' else d[ix][mm].mean())
    lo, hi = np.percentile(out, [2.5, 97.5]); return est, lo, hi
def fmt(e, lo, hi, k): return (f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]' if k == 'sum' else f'{e:+.3f} [{lo:+.3f}, {hi:+.3f}]')
L = []; P = lambda s='': L.append(s); SUM = {}
P(f'题数 {len(T)}，视频 {len(vids)}；条件 {", ".join(NM[c] for c in C)}')
P(); P('## 各条件答对题数（答对率）'); P()
P('| 题组 | 题数 | 视频数 | ' + ' | '.join(NM[c] for c in C) + ' | ovo-65 全部 KV |'); P('|' + '---|' * (len(C) + 4))
for g, m in GR:
    if m.sum() == 0: continue
    P(f'| {g} | {m.sum()} | {T.video.values[m].astype(str).tolist().__len__() and len(set(T.video.values[m]))} | ' + ' | '.join(f'{T["c_" + c].values[m].sum()} ({100 * T["c_" + c].values[m].mean():.1f}%)' for c in C) + f' | {int(T.c_F65.values[m].sum())} |')
CMP = [('w120', 'w9'), ('unl', 'w9'), ('w30', 'w9'), ('w600', 'w9'), ('w120', 'w30'), ('w600', 'w120'), ('unl', 'w600'), ('flash', 'unl')]
CMP = [(a, b) for a, b in CMP if a in C and b in C]
P(); P('## 配对差（按视频重抽样 10,000 次，95% 区间）：答对题数差 / 正确选项对数概率差（每题平均）/ 分差变化（每题平均）'); P()
P('| 比较 | 题组 | 题数 | 视频数 | 答对题数差 | 对数概率差 | 分差变化 |'); P('|---|---|---|---|---|---|---|')
for a, b in CMP:
    for g, m in GR:
        if m.sum() == 0: continue
        if (a, b) not in (('w120', 'w9'), ('unl', 'w9')) and g != '全部' and not g.startswith('视频'): continue
        r_ = {}
        for k, pre in (('sum', 'c_'), ('mean', 'lp_'), ('mean', 'm_')):
            d = (T[pre + a] - T[pre + b]).values.astype(float); r_[pre] = boot(d, m, k)
        SUM[f'{a}-{b}|{g}'] = {k: [round(float(u), 4) for u in v] for k, v in r_.items()}
        P(f'| {NM[a]} − {NM[b]} | {g} | {m.sum()} | {len(set(T.video.values[m]))} | {fmt(*r_["c_"], "sum")} | {fmt(*r_["lp_"], "mean")} | {fmt(*r_["m_"], "mean")} |')
P(); P('## 逐题翻转（只甲对 / 只乙对），噪声下限 = 不限·原内核 vs 不限'); P()
for a, b in CMP:
    ca, cb = T['c_' + a].values, T['c_' + b].values; P(f'- {NM[a]} vs {NM[b]}：只{NM[a]}对 {int(((ca == 1) & (cb == 0)).sum())}，只{NM[b]}对 {int(((ca == 0) & (cb == 1)).sum())}')
for a in ('w120', 'unl'):
    if a not in C: continue
    sel = T[(T['c_' + a] == 1) & (T.c_w9 == 0)]
    P(); P(f'### {NM[a]} 对、9 秒错的 {len(sel)} 题（其中 不限·原内核 也对的 {int(sel.c_flash.sum()) if "c_flash" in sel else "-"}）'); P()
    P('| id | 视频 | 时长秒 | 题型 | 证据秒 | 跨度 | 离结尾 | ' + ' | '.join(NM[c] for c in C) + ' | 分差 ' + NM[a] + ' / 9 秒 |'); P('|' + '---|' * (8 + len(C)))
    for _, r in sel.sort_values(['video', 'id']).iterrows():
        P(f'| {r.id} | {r.video} | {r.dur:.0f} | {TZ[r.task]} | {r.ev_a:.0f}–{r.ev_b:.0f} | {r.span:.0f} | {r.toend:.0f} | ' + ' | '.join(str(int(r['c_' + c])) for c in C) + f' | {r["m_" + a]:+.2f} / {r.m_w9:+.2f} |')
P(); P('## 表示层：键值相对“不限”的相对差（各层所有块平均；证据块 vs 非证据块，每题平均）'); P()
KV = {v: dict(np.load(f'{D}/kv/{v}.npz')) for v in vids if os.path.exists(f'{D}/kv/{v}.npz')}
FULL = [3, 7, 11, 15, 19, 23, 27, 31]
if KV:
    for c in [c for c in C if c != 'unl']:
        lay = np.mean([KV[v][c][:, 0].astype(float).mean(1) for v in KV], 0)
        ev, ne = [], []
        for _, r in T.iterrows():
            a_ = KV[r.video][c][:, 0].astype(float); nC = a_.shape[1]; k0 = int(np.floor(r.ev_a)); k1 = max(k0 + 1, int(np.ceil(r.ev_b))); msk = np.zeros(nC, bool); msk[max(0, k0):min(nC, k1)] = True
            ev.append(a_[:, msk].mean(1)); ne.append(a_[:, ~msk].mean(1))
        P(f'- {NM[c]}：键相对差 各层 ' + ' '.join(f'L{l}={u:.3f}' for l, u in zip(FULL, lay)) + f'；最后一层 证据块 {np.nanmean(ev, 0)[-1]:.3f} / 非证据块 {np.nanmean(ne, 0)[-1]:.3f}；问题末位隐藏状态余弦距离中位数 {np.median(T["cosd_" + c]):.4f}')
P(); P('## 与 ovo-65 全部 KV（F）的一致性'); P()
if 'flash' in C:
    P(f'- 不限·原内核 答对与 ovo-65 F 相同的题 {int((T.c_flash == T.c_F65).sum())}/{len(T)}；分差最大差 {np.abs(T.m_flash - T.m_F65).max():.3f}')
P(f'- 不限 答对与 ovo-65 F 相同的题 {int((T.c_unl == T.c_F65).sum())}/{len(T)}')
os.makedirs(OUT, exist_ok=True)
open(f'{OUT}/summary.md', 'w').write('\n'.join(L) + '\n'); json.dump(SUM, open(f'{OUT}/summary.json', 'w'), ensure_ascii=False, indent=0)
T.to_csv(f'{OUT}/an82_perq.csv', index=False)
print('\n'.join(L))

