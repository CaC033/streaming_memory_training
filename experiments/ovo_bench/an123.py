"""ovo-123 summary tables (CPU): results/r123/lvb/<video>.jsonl (m123.py). Right = argmax letter score == gt. Original order = o0; order-averaged =
each original option's score summed over the 4 cyclic orders, then argmax (as an115-an117). Intervals: 95% bootstrap over the 20 videos, 5,000
multinomial resamples, seed 123. Pre-stated reading (order-averaged, ordinary softmax, the better of W1 / W2 = the one with more own right):
own - r0 >= -3 no conflict; own - other >= +8 and own >= r0 content-specific gain; own - r0 <= -8 conflict; otherwise partial."""
import json, glob, os, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r123'; L = []; P = L.append
rows = []; VR = []
for f in sorted(glob.glob(f'{R}/lvb/*.jsonl')):
    for l in open(f): r = json.loads(l); (rows if r['kind'] == 'q' else VR).append(r)
rows.sort(key=lambda r: r['id']); vids = sorted({r['video'] for r in rows}); cl = np.array([vids.index(r['video']) for r in rows])
W5 = np.random.default_rng(123).multinomial(len(vids), [1 / len(vids)] * len(vids), size=5000)
def est(v): v = np.asarray(v, float); b = W5 @ np.bincount(cl, weights=v, minlength=len(vids)); lo, hi = np.percentile(b, [2.5, 97.5]); return v.sum(), lo, hi
f3 = lambda t: f'{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]'
def right(key, avg):
    out = []
    for r in rows:
        if not avg: out.append(float(np.argmax(r['lg'][f'{key}@o0']) == r['gt'])); continue
        S = np.zeros(4)
        for k in range(4): sc = np.array(r['lg'][f'{key}@o{k}'], float); S += sc[[(j - k) % 4 for j in range(4)]]
        out.append(float(np.argmax(S) == r['gt']))
    return np.array(out)
P('# ovo-123 汇总'); P('')
P(f'- {len(rows)} 题，{len(vids)} 个视频；GPU {sorted({v["gpu"].replace("NVIDIA ", "") for v in VR})}；作业 {sorted({v["job"] for v in VR})}')
P('- 作业内检查（每个作业第一个视频）：' + '；'.join(sorted({json.dumps(v['smoke'], ensure_ascii=False) for v in VR if v['smoke']})))
P(f"- 每个视频：组数 {min(v['G'] for v in VR)}–{max(v['G'] for v in VR)}，片段数 {min(v['nT'] for v in VR)}–{max(v['nT'] for v in VR)}；问题位置 mp {min(v['mp'] for v in VR)}–{max(v['mp'] for v in VR)}；第一段 / 最后一段的写入位置 例 {VR[0]['video']}：{VR[0]['TPOS_first_last']}（mp {VR[0]['mp']}）；离线前缀 QMP = {VR[0]['QMP']}，流前缀 P = {VR[0]['P']}")
P(f"- 用时（秒，合计）：W1 写入 {sum(v['sec']['w1'] for v in VR):.0f}，流（含 W2 旁路写入）{sum(v['sec']['stream'] for v in VR):.0f}，完整缓存的读 {sum(v['sec']['reads_full'] for v in VR):.0f}，遮掉细节库的读 {sum(v['sec']['reads_masked'] for v in VR):.0f}；显存峰值 {max(v['gb_peak'] for v in VR)} GB"); P('')
# r0 reproduction
ref = {}
for f in glob.glob(f'{B}/results/r116/lvb/*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['kind'] == 'q': ref[r['id']] = r['lg']['carved_none']
r0o = right('r0', False); same = sum(int(np.argmax(r['lg']['r0@o0']) == np.argmax(ref[r['id']])) for r in rows if r['id'] in ref); rr = sum(int(np.argmax(ref[r['id']]) == r['gt']) for r in rows if r['id'] in ref)
P(f'- r0（细节库、片段区划出不读，原顺序）答对 {int(r0o.sum())}；ovo-116 同一读法 {rr}；两次选的字母相同 {same}/{len(rows)}'); P('')
MAIN = {}
for avg, lab in ((True, '4 种选项循环顺序平均后计分'), (False, '原选项顺序')):
    P(f'## 完整系统（前缀 + 细节库 + 最近窗口 + 片段区，普通同一个 softmax），{lab}'); P('')
    r0 = right('r0', avg); P(f'- r0 细节库、片段区不读：{int(r0.sum())}'); P('')
    P('| 写法 | 本视频片段 | 别的视频片段 | 本视频 − r0 | 别的视频 − r0 | 本视频 − 别的视频 |'); P('|---|---|---|---|---|---|')
    for w, wl in (('W1', 'W1 从提示前缀状态写入'), ('W2', 'W2 从当前流状态写入')):
        o, x = right(f'{w}:own', avg), right(f'{w}:other', avg)
        P(f'| {wl} | {int(o.sum())} | {int(x.sum())} | {f3(est(o - r0))} | {f3(est(x - r0))} | {f3(est(o - x))} |')
        if avg: MAIN[w] = (o, x, r0)
    P('')
# per question vs r0
P('## 逐题与 r0 比（换序平均）：细节库单独答对的题里被片段区读错了几题（冲突），细节库单独答错的题里读对了几题（互补）'); P('')
P('| 写法与片段 | r0 对 → 加片段后错 | r0 错 → 加片段后对 | 净 |'); P('|---|---|---|---|')
r0 = right('r0', True)
for w in ('W1', 'W2'):
    for s_, sl in (('own', '本视频'), ('other', '别的视频')):
        a = right(f'{w}:{s_}', True); P(f'| {w} {sl} | {int(((r0 == 1) & (a == 0)).sum())} | {int(((r0 == 0) & (a == 1)).sum())} | {int(a.sum() - r0.sum()):+d} |')
P('')
P('## 按题型（换序平均）'); P('')
P('| 题型 | 题数 | r0 | W1 本视频（对→错 / 错→对） | W1 别的视频 | W2 本视频（对→错 / 错→对） | W2 别的视频 |'); P('|---|---|---|---|---|---|---|')
tasks = sorted({r['task'] for r in rows})
A = {k: right(k, True) for k in ('W1:own', 'W1:other', 'W2:own', 'W2:other')}
for t in tasks:
    m = np.array([r['task'] == t for r in rows]); f = lambda k: f"{int(A[k][m].sum())}（{int(((r0 == 1) & (A[k] == 0) & m).sum())} / {int(((r0 == 0) & (A[k] == 1) & m).sum())}）"
    P(f"| {t} | {int(m.sum())} | {int(r0[m].sum())} | {f('W1:own')} | {f('W1:other')} | {f('W2:own')} | {f('W2:other')} |")
P('')
P('## 单独 softmax × 常数门（m111g 结构，不训练，W1，原顺序）'); P('')
r0o = right('r0', False); P('| 门 g | 本视频 | 别的视频 | 本视频 − r0 | 本视频 − 别的视频 |'); P('|---|---|---|---|---|')
for gv in ('0.1', '0.2', '0.4'):
    o, x = right(f'g{gv}:W1:own', False), right(f'g{gv}:W1:other', False); P(f'| {gv} | {int(o.sum())} | {int(x.sum())} | {f3(est(o - r0o))} | {f3(est(o - x))} |')
P('')
for avg, lab in ((True, '换序平均'), (False, '原顺序')):
    P(f'## 遮掉细节库（前缀 + 最近窗口 + 片段区，普通 softmax），{lab}'); P('')
    mn = right('masked_none', avg); P(f'- 不读片段：{int(mn.sum())}'); P('')
    P('| 写法 | 本视频 | 别的视频 | 本视频 − 不读 | 本视频 − 别的视频 |'); P('|---|---|---|---|---|')
    for w in ('W1', 'W2'):
        o, x = right(f'masked_{w}:own', avg), right(f'masked_{w}:other', avg); P(f'| {w} | {int(o.sum())} | {int(x.sum())} | {f3(est(o - mn))} | {f3(est(o - x))} |')
    P('')
P('## 读本视频片段时问题最后一个 token 的注意力去向（普通 softmax，原顺序，头平均，全部题平均）'); P('')
P('| 写法 | 层 | 前缀 | 细节库 | 最近窗口 | 片段区 | 问题本身 | 证据组在片段区内的份额 / 均匀值 |'); P('|---|---|---|---|---|---|---|---|')
for w in ('W1', 'W2'):
    for li in sorted({k for r in rows for k in r['att'].get(w, {})}, key=int):
        a = np.array([r['att'][w][li] for r in rows if w in r['att']]); m = a.mean(0)
        P(f'| {w} | {li} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.3f} | {m[3]:.3f} | {m[4]:.3f} | {m[5]:.2f} |')
P('')
best = max(MAIN, key=lambda w: MAIN[w][0].sum()); o, x, r0 = MAIN[best]; d0 = est(o - r0); dx = est(o - x)
vs = []
if d0[0] >= -3: vs.append('不冲突')
if dx[0] >= 8 and o.sum() >= r0.sum(): vs.append('系统里有与内容有关的增益')
if d0[0] <= -8: vs.append('冲突')
v = '；'.join(vs) if vs else '部分'
P('## 事先写定的判读（换序平均，普通 softmax，W1 / W2 中本视频答对较多的一个）'); P('')
P(f'- 取 {best}：本视频 {int(o.sum())}，r0 {int(r0.sum())}，别的视频 {int(x.sum())}；本视频 − r0 {f3(d0)}，本视频 − 别的视频 {f3(dx)} → **{v}**')
open(f'{R}/an123_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
