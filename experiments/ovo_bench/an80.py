"""ovo-80 analysis: per-condition accuracy, paired differences with video-bootstrap 95% CIs (10,000 resamples, shared weights),
by question type / subtype / video length; type-difference contrasts; flip tables vs numeric-noise floor; KV relative-difference profile."""
import json, glob, sys, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
pat = sys.argv[1] if len(sys.argv) > 1 else f'{B}/results/r80/raw/part*.jsonl'
out_md = sys.argv[2] if len(sys.argv) > 2 else f'{B}/results/r80/summary.md'
META = {q['key']: q for x in json.load(open(f'{B}/results/r80/videos.json')) for q in x['qs']}
recs = {}
for f in sorted(glob.glob(pat)):
    for l in open(f):
        r = json.loads(l); recs[r['video']] = r
recs = list(recs.values()); C = ['unl', 'w30', 'w9', 'flash', 'shuf', 'shuf9', 'qonly']
NAME = dict(unl='不限', w30='30 秒', w9='9 秒', flash='不限·原内核', shuf='打乱·不限', shuf9='打乱·9 秒', qonly='只给问题')
vid, typ, dur = [], [], []; X = {c: dict(acc=[], lp=[], mg=[]) for c in C}
for vi, r in enumerate(recs):
    for j, k in enumerate(r['keys']):
        m = META[k]; a = m['answer']; vid.append(vi); typ.append(m['type']); dur.append(r['nC'])
        for c in C:
            s = np.array(r['sc'][c][j]); ls = s - np.logaddexp.reduce(s); o = np.delete(s, a)
            X[c]['acc'].append(float(np.argmax(s) == a)); X[c]['lp'].append(ls[a]); X[c]['mg'].append(s[a] - o.max())
vid = np.array(vid); typ = np.array(typ); dur = np.array(dur); X = {c: {k: np.array(v) for k, v in d.items()} for c, d in X.items()}
nv = len(recs); N = len(vid); R = 10000; rng = np.random.default_rng(80)
W = np.stack([np.bincount(rng.integers(0, nv, nv), minlength=nv) for _ in range(R)]).astype(np.float64)   # (R, nv)
G = {'全部': np.ones(N, bool), '因果': np.isin(typ, ['CW', 'CH']), '时间': np.isin(typ, ['TN', 'TC', 'TP']), '描述': np.isin(typ, ['DO', 'DL', 'DC']),
     '视频 ≤30 秒': dur <= 30, '视频 31–60 秒': (dur > 30) & (dur <= 60), '视频 >60 秒': dur > 60}
for t in ['CW', 'CH', 'TN', 'TC', 'TP', 'DO', 'DL', 'DC']: G[t] = typ == t
def vsum(v, g): return np.bincount(vid[g], weights=v[g], minlength=nv)
def boot_mean(v, g):
    s = vsum(v, g); n = W @ vsum(np.ones(N), g); return np.where(n > 0, W @ s / np.maximum(n, 1), np.nan)
def ci(b): return np.nanpercentile(b, [2.5, 97.5])
L = []; P = lambda *a: L.append(' '.join(str(x) for x in a))
P(f'# ovo-80 汇总（{nv} 个视频，{N} 题；按视频重抽样 {R} 次）\n')
P('## 各条件答对题数\n'); P('| 题组 | 题数 | ' + ' | '.join(NAME[c] for c in C) + ' |'); P('|' + '---|' * (len(C) + 2))
for gn, g in G.items(): P(f'| {gn} | {g.sum()} | ' + ' | '.join(f"{int(X[c]['acc'][g].sum())} ({100 * X[c]['acc'][g].mean():.1f}%)" for c in C) + ' |')
CMP = [('unl', 'w9'), ('w30', 'w9'), ('unl', 'w30'), ('unl', 'shuf'), ('shuf', 'shuf9'), ('flash', 'unl'), ('unl', 'qonly')]
summ = {}
for met, mn in [('acc', '答对题数差'), ('lp', '正确选项对数概率差（每题平均）'), ('mg', '分差变化（正确减最强错误，每题平均）')]:
    P(f'\n## 配对差：{mn}\n'); P('| 题组 | ' + ' | '.join(f'{NAME[a]} − {NAME[b]}' for a, b in CMP) + ' |'); P('|' + '---|' * (len(CMP) + 1))
    for gn, g in G.items():
        cells = []
        for a, b in CMP:
            d = X[a][met] - X[b][met]; bt = boot_mean(d, g); lo, hi = ci(bt); pt = d[g].mean()
            if met == 'acc': cells.append(f'{int(round(d[g].sum())):+d} 题 [{lo * g.sum():+.0f}, {hi * g.sum():+.0f}]')
            else: cells.append(f'{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]')
            summ[f'{met}|{gn}|{a}-{b}'] = [float(pt), float(lo), float(hi)]
        P(f'| {gn} ({g.sum()}) | ' + ' | '.join(cells) + ' |')
# interaction: window gain with order kept vs shuffled
P('\n## 窗口变长的好处：保留顺序 vs 打乱顺序\n'); P('|题组 | 指标 | （不限 − 9 秒）−（打乱·不限 − 打乱·9 秒）|'); P('|---|---|---|')
for gn in ['全部', '因果', '时间', '描述']:
    g = G[gn]
    for met in ['acc', 'lp']:
        d = (X['unl'][met] - X['w9'][met]) - (X['shuf'][met] - X['shuf9'][met]); lo, hi = ci(boot_mean(d, g))
        P(f'| {gn} | {"答对率（百分点）" if met == "acc" else "对数概率"} | {(100 if met == "acc" else 1) * d[g].mean():+.3f} [{(100 if met == "acc" else 1) * lo:+.3f}, {(100 if met == "acc" else 1) * hi:+.3f}] |')
# type contrasts
P('\n## 题型差异（每题平均差之差；答对率单位为百分点）\n'); P('| 比较 | 指标 | 时间 − 描述 | 因果 − 描述 |'); P('|---|---|---|---|')
for a, b in [('unl', 'w9'), ('w30', 'w9'), ('unl', 'shuf')]:
    for met in ['acc', 'lp']:
        d = X[a][met] - X[b][met]; k = 100 if met == 'acc' else 1; cells = []
        for t in ['时间', '因果']:
            bt = boot_mean(d, G[t]) - boot_mean(d, G['描述']); lo, hi = ci(bt); pt = d[G[t]].mean() - d[G['描述']].mean()
            cells.append(f'{k * pt:+.3f} [{k * lo:+.3f}, {k * hi:+.3f}]'); summ[f'typediff|{met}|{t}-描述|{a}-{b}'] = [float(pt), float(lo), float(hi)]
        P(f'| {NAME[a]} − {NAME[b]} | {"答对率" if met == "acc" else "对数概率"} | ' + ' | '.join(cells) + ' |')
# flips
P('\n## 翻转（全部题）\n'); P('| 比较 | 只有前者答对 | 只有后者答对 |'); P('|---|---|---|')
for a, b in CMP[:6]:
    A, Bb = X[a]['acc'] > 0, X[b]['acc'] > 0; P(f'| {NAME[a]} vs {NAME[b]} | {int((A & ~Bb).sum())} | {int((~A & Bb).sum())} |')
# KV relative difference profile
P('\n## 键值相对差（对“不限”；每层，按块位置分组，视频平均）\n'); P('| 条件 | 层 | K：块 0–8 | K：块 9–29 | K：块 ≥30 | V：块 ≥30 |'); P('|---|---|---|---|---|---|')
for c in ['w9', 'w30', 'flash']:
    for li in ['3', '7', '15', '23', '31']:
        acc = {b: [] for b in ['k0', 'k1', 'k2', 'v2']}
        for r in recs:
            K, V_ = np.array(r['kv'][c][li][0]), np.array(r['kv'][c][li][1])
            acc['k0'].append(K[:9].mean())
            if len(K) > 9: acc['k1'].append(K[9:30].mean())
            if len(K) > 30: acc['k2'].append(K[30:].mean()); acc['v2'].append(V_[30:].mean())
        f = lambda v: f'{np.mean(v):.4f}' if v else '—'
        P(f'| {NAME[c]} | {li} | {f(acc["k0"])} | {f(acc["k1"])} | {f(acc["k2"])} | {f(acc["v2"])} |')
chk = {}
for r in recs:
    for k, v in r['chk'].items():
        if isinstance(v, bool) or v is None: chk.setdefault(k, []).append(v)
P('\n## 逐视频检查\n')
for k, v in sorted(chk.items()): P(f'- {k}: 真 {sum(1 for x in v if x is True)} / 假 {sum(1 for x in v if x is False)} / 不适用 {sum(1 for x in v if x is None)}')
w30eq = [r['sc']['w30'] == r['sc']['unl'] for r in recs if r['nC'] <= 30]
P(f'- 时长 ≤30 秒的视频，30 秒与不限答案分数逐位相同：{sum(w30eq)} / {len(w30eq)}')
dmax = max(max(abs(a - b) for sa, sb in zip(r['sc']['flash'], r['sc']['unl']) for a, b in zip(sa, sb)) for r in recs)
P(f'- 不限·原内核 与 不限 的字母分数最大绝对差：{dmax:.4f}')
P(f'- 耗时：每视频平均 {np.mean([r["t"]["total"] for r in recs]):.1f} 秒，合计 {sum(r["t"]["total"] for r in recs) / 3600:.2f} 小时；峰值显存最大 {max(r["peak_gb"] for r in recs)} GB')
open(out_md, 'w').write('\n'.join(L) + '\n'); json.dump(summ, open(out_md.replace('.md', '.json'), 'w'), ensure_ascii=False, indent=0)
print('\n'.join(L))

