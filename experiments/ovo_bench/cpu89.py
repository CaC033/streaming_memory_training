"""ovo-89 CPU part: per question, choose between a segment read and the no-segment base read by the larger answer confidence
(max softmax prob, or top1-top2 prob margin). Fit (read, rule) on videos 0-9 of data/qsel51.json order, report on videos 10-19; oracle = right if
either is right. Paired diffs vs base: video bootstrap 10,000. Usage: cpu89.py <result dir with v/*.jsonl> <base key> <out prefix> [stream:key ...]
Keys are 'read' names in r['lg']; for ovo-89 files a key may be 'stream|read' (lg nested per stream)."""
import json, glob, sys, os, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
D, BASE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; KEYS = sys.argv[4:]
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; FIT = set(VALL[:10]); TEST = set(VALL[10:])
rows = [json.loads(l) for f in sorted(glob.glob(f'{D}/v/*.jsonl')) for l in open(f)]; rows = [r for r in rows if r['kind'] == 'q']
def get(r, k):
    if '|' in k: s, c = k.split('|'); return r['lg'][s][c] if s in r['lg'] and c in r['lg'][s] else None
    return r['lg'].get(k)
def conf(lg, rule):
    p = np.exp(np.array(lg) - np.logaddexp.reduce(lg)); s = np.sort(p)[::-1]; return s[0] if rule == 'maxprob' else s[0] - s[1]
gt = np.array([r['gt'] for r in rows]); vid = np.array([r['video'] for r in rows]); n = len(rows)
G65 = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id'); ids = [r['id'] for r in rows]
grp = {'全部': np.ones(n, bool), '全部记住对、有界错': np.array([bool(G65.loc[i, 'strict']) for i in ids]), '有界对、全部记住错': np.array([bool(G65.loc[i, 'reverse']) for i in ids]),
       '两者都对': np.array([bool(G65.loc[i, 'bothright']) for i in ids])}
cb = np.array([np.argmax(get(r, BASE)) == r['gt'] for r in rows]).astype(float)
def choose(k, rule):
    out = []
    for r in rows:
        a, b = get(r, k), get(r, BASE)
        if a is None: out.append(np.argmax(b) == r['gt']); continue
        out.append((np.argmax(a) if conf(a, rule) > conf(b, rule) else np.argmax(b)) == r['gt'])
    return np.array(out, float)
def plain(k): return np.array([(np.argmax(get(r, k)) if get(r, k) is not None else np.argmax(get(r, BASE))) == r['gt'] for r in rows], float)
def oracle(k): return np.maximum(plain(k), cb)
vids = sorted(set(vid)); rng = np.random.default_rng(89)
def boot(d, mask):
    vv = sorted(set(vid[mask])); ix = {v: np.where((vid == v) & mask)[0] for v in vv}; e = d[mask].sum(); bs = []
    for _ in range(10000): bs.append(sum(d[ix[vv[j]]].sum() for j in rng.integers(0, len(vv), len(vv))))
    lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
fitm = np.isin(vid, list(FIT)); testm = np.isin(vid, list(TEST))
L = []; P = lambda s='': L.append(s)
P(f'拟合视频（0–9）：{", ".join(VALL[:10])}'); P(f'报告视频（10–19）：{", ".join(VALL[10:])}'); P(f'题数：拟合 {fitm.sum()}，报告 {testm.sum()}；底座读法键 {BASE}')
P(); P('## 全部读法、全部规则（20 个视频；括号内为与底座的配对差与 95% 区间）'); P()
P('| 读段读法 | 直接读段 | 按最大概率选 | 按前两名概率差选 | 逐题取较好者（上限） | 拟合视频上：最大概率 / 概率差 |'); P('|---|---|---|---|---|---|')
best = None
for k in KEYS:
    pl = plain(k); mp = choose(k, 'maxprob'); mg = choose(k, 'margin'); orc = oracle(k)
    P(f'| {k} | {int(pl.sum())}（{boot(pl - cb, np.ones(n, bool))}） | {int(mp.sum())}（{boot(mp - cb, np.ones(n, bool))}） | {int(mg.sum())}（{boot(mg - cb, np.ones(n, bool))}） | {int(orc.sum())} | {int(mp[fitm].sum())} / {int(mg[fitm].sum())} |')
    for rule, arr in (('maxprob', mp), ('margin', mg)):
        sc = arr[fitm].sum()
        if best is None or sc > best[0]: best = (sc, k, rule)
P(f'- 底座：全部 {int(cb.sum())}，拟合视频 {int(cb[fitm].sum())}，报告视频 {int(cb[testm].sum())}')
_, bk, br = best; arr = choose(bk, br); orc = oracle(bk); pl = plain(bk)
P(); P(f'## 在拟合视频上选出的组合：读法 {bk}，规则 {"按最大概率" if br == "maxprob" else "按前两名概率差"}；在报告视频（10–19）上的结果'); P()
P('| 题组 | 题数 | 底座 | 直接读段 | 按置信度选 | 与底座差 | 只它对 / 只底座对 | 逐题取较好者（上限） |'); P('|---|---|---|---|---|---|---|---|')
for g, m in grp.items():
    mm = m & testm; d = arr - cb
    P(f'| {g} | {mm.sum()} | {int(cb[mm].sum())} | {int(pl[mm].sum())} | {int(arr[mm].sum())} | {boot(d, mm)} | {int((d[mm] > 0).sum())} / {int((d[mm] < 0).sum())} | {int(orc[mm].sum())} |')
P(); P('## 同一组合在全部 20 个视频上'); P()
P('| 题组 | 题数 | 底座 | 直接读段 | 按置信度选 | 与底座差 | 只它对 / 只底座对 | 逐题取较好者（上限） |'); P('|---|---|---|---|---|---|---|---|')
for g, m in grp.items():
    d = arr - cb; P(f'| {g} | {m.sum()} | {int(cb[m].sum())} | {int(pl[m].sum())} | {int(arr[m].sum())} | {boot(d, m)} | {int((d[m] > 0).sum())} / {int((d[m] < 0).sum())} | {int(orc[m].sum())} |')
os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True); open(OUT + '.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
