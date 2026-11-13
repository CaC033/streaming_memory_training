"""ovo-88 analysis: right counts, paired diffs vs base (video bootstrap 10,000), margins, groups, attention shares, selection hit rates, bytes."""
import json, glob, sys, os, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
D = sys.argv[1] if len(sys.argv) > 1 else f'{B}/results/r88'; OUT = sys.argv[2] if len(sys.argv) > 2 else D
rows, vrows = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        x = json.loads(l); (rows if x['kind'] == 'q' else vrows).append(x)
C = ['base', 'A', 'B', 'C', 'D', 'Dq', 'E', 'F']
NM = {'base': '底座（不读段区）', 'A': 'A 本视频全部段', 'B': 'B 别的视频全部段', 'C': 'C 按问题挑 1 段', 'D': 'D 按问题挑 3 段', 'Dq': 'D′ 按问题+选项挑 3 段',
      'E': 'E 随机 3 段（5 次平均）', 'F': 'F 与证据重叠的段（上限）'}
gt = np.array([r['gt'] for r in rows]); n = len(rows)
def cm(lg, g):
    lg = np.array(lg); o = lg.copy(); o[g] = -np.inf; return float(np.argmax(lg) == g), float(lg[g] - o.max())
COR, MAR = {}, {}
for c in C:
    cc, mm = [], []
    for r in rows:
        if c == 'E': z = [cm(r['lg'][f'E{d}'], r['gt']) for d in range(5)]; cc.append(np.mean([a for a, _ in z])); mm.append(np.mean([b for _, b in z]))
        else:
            k = c if c in r['lg'] else 'base'; a, b = cm(r['lg'][k], r['gt']); cc.append(a); mm.append(b)
    COR[c] = np.array(cc); MAR[c] = np.array(mm)
nF0 = sum('F' not in r['lg'] for r in rows)
T = pd.DataFrame([dict(id=r['id'], video=r['video'], task=r['task'], dur=r['nC']) for r in rows])
G65 = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id')
for g in ('strict', 'reverse', 'bothright'): T[g] = T.id.map(G65[g]).astype(bool)
GR = [('全部', np.ones(n, bool)), ('全部记住对、有界错', T.strict.values), ('有界对、全部记住错', T.reverse.values), ('两者都对', T.bothright.values),
      ('视频 <40 分钟', T.dur.values < 2400), ('视频 40–50 分钟', (T.dur.values >= 2400) & (T.dur.values <= 3000)), ('视频 >50 分钟', T.dur.values > 3000)]
vids = sorted(T.video.unique()); vix = {v: np.where(T.video.values == v)[0] for v in vids}
rng = np.random.default_rng(88); BS = [np.concatenate([vix[vids[j]] for j in rng.integers(0, len(vids), len(vids))]) for _ in range(10000)]
def boot(d, mask, kind):
    est = d[mask].sum() if kind == 'sum' else d[mask].mean(); out = []
    for ix in BS:
        mm = mask[ix]
        if not mm.any():
            if kind == 'sum': out.append(0.0)
            continue
        out.append(d[ix][mm].sum() if kind == 'sum' else d[ix][mm].mean())
    lo, hi = np.percentile(out, [2.5, 97.5]); return est, lo, hi
fs = lambda e, lo, hi: f'{e:+.1f} [{lo:+.1f}, {hi:+.1f}]' if abs(e - round(e)) > 1e-9 else f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
fm = lambda e, lo, hi: f'{e:+.3f} [{lo:+.3f}, {hi:+.3f}]'
L = []; P = lambda s='': L.append(s)
P(f'题数 {n}，视频 {len(vids)}；F 在 {nF0} 题上没有与证据重叠的段，这些题 F 记为底座读法')
P(); P('## 各读法答对题数（E 为 5 次随机抽取的平均）'); P()
P('| 题组 | 题数 | ' + ' | '.join(NM[c] for c in C) + ' |'); P('|' + '---|' * (len(C) + 2))
for g, m in GR: P(f'| {g} | {m.sum()} | ' + ' | '.join((f'{COR[c][m].sum():.1f}' if c == 'E' else f'{int(COR[c][m].sum())}') for c in C) + ' |')
P(); P('## 与底座的配对差（按视频重抽样 10,000 次，95% 区间）：答对题数差 / 分差变化（正确选项 − 最强错误选项，每题平均）/ 只它对 / 只底座对'); P()
P('| 读法 | 题组 | 题数 | 答对题数差 | 分差变化 | 只它对 / 只底座对 |'); P('|---|---|---|---|---|---|')
SUM = {}
for c in C[1:]:
    for g, m in GR[:4]:
        d = COR[c] - COR['base']; r1 = boot(d, m, 'sum'); r2 = boot(MAR[c] - MAR['base'], m, 'mean'); SUM[f'{c}|{g}'] = [round(float(u), 3) for u in r1 + r2]
        a_ = ((COR[c] - COR['base']).clip(0)[m]).sum(); b_ = ((COR['base'] - COR[c]).clip(0)[m]).sum()
        P(f'| {NM[c]} | {g} | {m.sum()} | {fs(*r1)} | {fm(*r2)} | {a_:g} / {b_:g} |')
P(); P('## 读法之间'); P()
P('| 比较 | 题组 | 答对题数差 | 分差变化 |'); P('|---|---|---|---|')
for a, b in [('A', 'B'), ('D', 'E'), ('Dq', 'E'), ('C', 'E'), ('F', 'D'), ('F', 'A'), ('D', 'A')]:
    for g, m in GR[:2]:
        P(f'| {NM[a]} − {NM[b]} | {g} | {fs(*boot(COR[a] - COR[b], m, "sum"))} | {fm(*boot(MAR[a] - MAR[b], m, "mean"))} |')
FULL = [3, 7, 11, 15, 19, 23, 27, 31]
P(); P('## 答题时最后一个问题 token 的注意力（题平均、头平均）：段区份额 / 证据段份额（证据段 = 所读段中与证据重叠者；B 为同一时刻的段）'); P()
P('| 读法 | ' + ' | '.join(f'第{l}层' for l in FULL) + ' |'); P('|' + '---|' * 9)
for c in ['base', 'A', 'B', 'C', 'D', 'Dq', 'E0', 'F']:
    sh = np.array([[r['sh'][c][j][3] for j in range(8)] for r in rows if c in r['sh']])
    ev = [r['ev_share'][c] for r in rows if c in r['ev_share'] and r['ev_share'][c] is not None]; ev = np.array(ev) if ev else np.zeros((1, 8))
    P(f"| {NM.get(c, 'E 随机 3 段（第 1 次抽取）')} | " + ' | '.join(f'{sh[:, j].mean():.3f} / {ev[:, j].mean():.3f}' for j in range(8)) + ' |')
P(); P('## 挑段命中证据的题比例（所选段中至少一段与证据重叠）'); P()
hit = lambda k: np.mean([r['sel'][k] for r in rows])
P(f"- C 挑 1 段：{hit('C_hit'):.3f}；D 挑 3 段：{hit('D_hit'):.3f}；D′ 问题+选项挑 3 段：{hit('Dq_hit'):.3f}；E 随机 3 段：{np.mean([np.mean(r['sel']['E_hit']) for r in rows]):.3f}；有证据重叠段的题（F 可读）：{np.mean([len(r['sel']['F']) > 0 for r in rows]):.3f}")
P(f"- 期末段组数中位 {int(np.median([r['sel']['ngroups'] for r in rows]))}；F 读的段数中位 {int(np.median([len(r['sel']['F']) for r in rows]))}")
for nm, k in (('C', 'C_hit'), ('D', 'D_hit'), ('Dq', 'Dq_hit')):
    m = np.array([r['sel'][k] for r in rows])
    P(f"- {NM[nm]}：命中的 {m.sum()} 题上比底座 {fs(*boot(COR[nm] - COR['base'], m, 'sum'))}，未命中的 {(~m).sum()} 题上 {fs(*boot(COR[nm] - COR['base'], ~m, 'sum'))}")
P(); P('## 字节（每视频期末，8 个全注意力层合计条目）'); P()
bt = sum(vr['info']['base']['entries_total_end'] for vr in vrows); st = sum(8 * vr['info']['stored_entries_per_layer'] for vr in vrows)
P(f"- 底座 {bt}；本视频段区另存 {st}（与底座之比 {(bt + st) / bt:.3f}）；别的视频段区同样大小；合并次数合计 {sum(vr['info']['own']['n_merge'] for vr in vrows)}，段区单层最多 {max(vr['info']['own']['max_entries'] for vr in vrows)} 条")
rd = lambda c: np.mean([8 * 10 * len(r['sel'][c]) for r in rows])
P(f"- 答题时多读的条目（每题平均，8 层合计）：A {np.mean([80 * r['sel']['ngroups'] for r in rows]):.0f}，C {rd('C'):.0f}，D {rd('D'):.0f}，F {np.mean([80 * len(r['sel']['F']) for r in rows]):.0f}；底座每视频期末 {bt / len(vrows):.0f}")
P(f"- 冒烟检查（视频行）：{[vr['smoke_checks'] for vr in vrows if vr['smoke_checks']]}")
P(f"- GPU：{dict(zip(*np.unique([vr['gpu'] for vr in vrows], return_counts=True)))}；每视频秒数合计 {sum(sum(v for k, v in vr['sec'].items()) for vr in vrows):.0f}")
os.makedirs(OUT, exist_ok=True); open(f'{OUT}/an88_out.md', 'w').write('\n'.join(L) + '\n'); json.dump(SUM, open(f'{OUT}/summary88.json', 'w'), ensure_ascii=False)
print('\n'.join(L))
