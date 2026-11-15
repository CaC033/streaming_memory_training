
import json, glob, csv, numpy as np
rng = np.random.default_rng(0)
def load(f): return {r['id']: r for r in (json.loads(l) for l in open(f)) if r.get('kind') == 'q'}
D = {}
for f in sorted(glob.glob('results/r123/lvb/*.jsonl')): D.update(load(f))
S = load('results/r118/eval/L_final_lvb.jsonl')
W = {int(r['qid']): r for r in csv.DictReader(open('results/r108/a108_perq.csv')) if r['set'] == 'lvb' and r['storage'] == '30s'}
ids = sorted(set(D) & set(S)); vids = np.array([D[i]['video'] for i in ids]); uv = sorted(set(vids)); P = print
def avg_right(lg, w, gt):
    ks = sorted(int(k.split('@o')[1]) for k in lg if k.startswith(w + '@o'))
    n = len(lg[f'{w}@o0']); tot = np.zeros(n)
    for k in ks:
        sc = np.array(lg[f'{w}@o{k}'], float)
        tot += np.array([sc[(i - k) % n] for i in range(n)])
    return float(int(np.argmax(tot)) == gt), len(ks)
chk = [avg_right(D[i]['lg'], 'r0', D[i]['gt']) for i in ids]
d = np.array([x[0] for x in chk]); w = 1 - d
P('# 细节库与片段的逐题对照，按 4 种选项顺序平均计分（LVBench，零 GPU）'); P('')
P(f'- 题数 {len(ids)}；每题顺序数 {set(x[1] for x in chk)}；细节库单独（ovo-123 的 r0）答对 {int(d.sum())}，答错 {int(w.sum())}')
so = np.array([avg_right(S[i]['lg'], 'own', S[i]['gt'])[0] for i in ids]); sx = np.array([avg_right(S[i]['lg'], 'other', S[i]['gt'])[0] for i in ids]); sn = np.array([avg_right(S[i]['lg'], 'none', S[i]['gt'])[0] for i in ids])
P(f'- 只给证据段（ovo-118 只训 LoRA，离线）：本视频 {int(so.sum())}，别的视频 {int(sx.sum())}，只给问题 {int(sn.sum())}')
wm = np.array([float(W[i]['K_own']) for i in ids]); wx = np.array([float(W[i]['K_other']) for i in ids])
sys1 = {k: np.array([avg_right(D[i]['lg'], k, D[i]['gt'])[0] for i in ids]) for k in ('W1:own', 'W1:other', 'W2:own', 'W2:other')}
def ci(x):
    per = {v: x[vids == v].sum() for v in uv}; b = [sum(per[v] for v in rng.choice(uv, len(uv))) for _ in range(4000)]
    return f"{x.sum():+.0f} [{np.percentile(b, 2.5):+.0f}, {np.percentile(b, 97.5):+.0f}]"
tk = np.array([D[i]['task'] for i in ids])
und = np.isin(tk, ['event understanding', 'reasoning', 'summarization']); det = ~und
P(''); P('## 1 细节库答错 / 答对的题上，片段单独读答对多少'); P('')
P('| 题的范围 | 题数 | 只给证据段：本视频 | 别的视频 | 只给问题 | 本 − 别 [95% 区间] | WeMM 相似度（位置已知）：本视频 / 别的视频 |'); P('|---|---|---|---|---|---|---|')
for lab, m in (('细节库答错，全部', w > 0), ('细节库答错，理解类（事件理解、推理、总结）', (w > 0) & und), ('细节库答错，细节类（认人认物、关键信息、时间定位）', (w > 0) & det),
               ('细节库答对，全部', d > 0), ('细节库答对，理解类', (d > 0) & und), ('细节库答对，细节类', (d > 0) & det)):
    mm = m.astype(float)
    P(f'| {lab} | {int(mm.sum())} | {int((mm*so).sum())} | {int((mm*sx).sum())} | {int((mm*sn).sum())} | {ci(mm*(so-sx))} | {int((mm*wm).sum())} / {int((mm*wx).sum())} |')
P(''); P('## 2 按题型：细节库答错的题'); P('')
P('| 题型 | 题数 | 细节库答对 | 细节库答错 | 其中证据段（本视频）答对 | 别的视频 | 只给问题 | WeMM 本视频 / 别的视频 |'); P('|---|---|---|---|---|---|---|---|')
for t in sorted(set(tk)):
    m = (tk == t).astype(float)
    P(f'| {t} | {int(m.sum())} | {int((m*d).sum())} | {int((m*w).sum())} | {int((m*w*so).sum())} | {int((m*w*sx).sum())} | {int((m*w*sn).sum())} | {int((m*w*wm).sum())} / {int((m*w*wx).sum())} |')
P(''); P('## 3 完整系统里放进同一个 softmax 时，理解类 / 细节类各自的变化（ovo-123，换序平均）'); P('')
P('| 读法 | 理解类 155 题答对 | 细节类 159 题答对 |'); P('|---|---|---|')
P(f'| 只用细节库 | {int((d*und).sum())} | {int((d*det).sum())} |')
for k, lab in (('W1:own', '前缀状态写，读本视频'), ('W1:other', '前缀状态写，读别的视频'), ('W2:own', '流状态写，读本视频'), ('W2:other', '流状态写，读别的视频')):
    P(f'| {lab} | {int((sys1[k]*und).sum())} | {int((sys1[k]*det).sum())} |')
