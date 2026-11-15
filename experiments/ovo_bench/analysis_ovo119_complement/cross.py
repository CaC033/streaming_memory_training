
import json, glob, numpy as np
rng = np.random.default_rng(0)
def load(f): return {r['id']: r for r in (json.loads(l) for l in open(f)) if r.get('kind') == 'q'}
D = {}
for f in sorted(glob.glob('results/r113/lvb/*.jsonl')): D.update(load(f))
S = load('results/r118/eval/L_final_lvb.jsonl'); N = load('results/r119/eval/N0_lvb.jsonl')
ids = sorted(set(D) & set(S) & set(N)); vids = np.array([D[i]['video'] for i in ids]); uv = sorted(set(vids))
P = print
P(f'# 细节库与片段的逐题对照（LVBench，原选项顺序，零 GPU）'); P('')
P(f'- 题数 {len(ids)}（r113 {len(D)}，r118 {len(S)}，r119 {len(N)}），视频 {len(uv)} 个')
P('- 细节库 = ovo-113 同作业的“划出片段预算、不读片段”（carved_none）；完整系统读片段 = ovo-111 第 150 步读本视频（own）')
P('- 只给证据段 = ovo-118 只训 LoRA 最后一步，离线、无细节库（own@o0 / other@o0 / none@o0）；全部片段 = ovo-119 不训练普通读法、合并 51 组（own@o0 / other@o0）'); P('')
def right(lg, gt): return float(int(np.argmax(lg)) == gt)
def ls(x): x = np.array(x, float); x = x - x.max(); return x - np.log(np.exp(x).sum())
gt = np.array([D[i]['gt'] for i in ids])
assert all(S[i]['gt'] == D[i]['gt'] == N[i]['gt'] for i in ids)
d = np.array([right(D[i]['lg']['carved_none'], D[i]['gt']) for i in ids])
sysown = np.array([right(D[i]['lg']['own'], D[i]['gt']) for i in ids])
arms = {'只给证据段（本视频）': [S[i]['lg']['own@o0'] for i in ids], '只给证据段（别的视频）': [S[i]['lg']['other@o0'] for i in ids], '只给问题（离线）': [S[i]['lg']['none@o0'] for i in ids],
        '全部片段（本视频）': [N[i]['lg']['own@o0'] for i in ids], '全部片段（别的视频）': [N[i]['lg']['other@o0'] for i in ids]}
R = {k: np.array([right(v[j], gt[j]) for j in range(len(ids))]) for k, v in arms.items()}
def ci(x):
    per = {v: x[vids == v].sum() for v in uv}; b = [sum(per[v] for v in rng.choice(uv, len(uv))) for _ in range(4000)]
    return f"{x.sum():+.0f} [{np.percentile(b, 2.5):+.0f}, {np.percentile(b, 97.5):+.0f}]"
P(f'细节库答对 {int(d.sum())}，答错 {int((1-d).sum())}；完整系统读片段（ovo-111）答对 {int(sysown.sum())}'); P('')
P('## 1 四格表：细节库 × 片段单独读'); P('')
P('| 片段单独读 | 片段读答对 | 两边都对 | 只有细节库对 | 只有片段读对 | 都错 |'); P('|---|---|---|---|---|---|')
for k, r in R.items():
    P(f'| {k} | {int(r.sum())} | {int((d*r).sum())} | {int((d*(1-r)).sum())} | {int(((1-d)*r).sum())} | {int(((1-d)*(1-r)).sum())} |')
P('')
w = (1 - d)
P(f"- 细节库答错的 {int(w.sum())} 题里：只给证据段（本视频）答对 {int((w*R['只给证据段（本视频）']).sum())}，别的视频的段 {int((w*R['只给证据段（别的视频）']).sum())}，只给问题 {int((w*R['只给问题（离线）']).sum())}；本视频 − 别的视频 {ci(w*(R['只给证据段（本视频）']-R['只给证据段（别的视频）']))}")
P(f"- 细节库答错的题里：全部片段（本视频）答对 {int((w*R['全部片段（本视频）']).sum())}，全部片段（别的视频）{int((w*R['全部片段（别的视频）']).sum())}；差 {ci(w*(R['全部片段（本视频）']-R['全部片段（别的视频）']))}")
P(f"- 细节库答对的 {int(d.sum())} 题里：只给证据段（本视频）答对 {int((d*R['只给证据段（本视频）']).sum())}，别的视频的段 {int((d*R['只给证据段（别的视频）']).sum())}，只给问题 {int((d*R['只给问题（离线）']).sum())}")
P('')
P('## 2 把两边的分数直接相加（各自先做 log-softmax，再相加取最大；不训练）'); P('')
P('| 片段一侧 | 权重 | 相加后答对 | 相加 − 细节库 [95% 区间] | 细节库错→相加对 / 细节库对→相加错 |'); P('|---|---|---|---|---|')
F = {}
for k, v in arms.items():
    for lam in (0.5, 1.0, 2.0):
        f = np.array([right(ls(D[i]['lg']['carved_none']) + lam * ls(v[j]), gt[j]) for j, i in enumerate(ids)]); F[(k, lam)] = f
        P(f'| {k} | {lam} | {int(f.sum())} | {ci(f - d)} | {int(((1-d)*f).sum())} / {int((d*(1-f)).sum())} |')
P('')
for a, b in (('只给证据段（本视频）', '只给证据段（别的视频）'), ('全部片段（本视频）', '全部片段（别的视频）'), ('只给证据段（本视频）', '只给问题（离线）')):
    P('- 相加后 ' + a + ' − ' + b + '：' + '；'.join(f'权重 {lam}: {ci(F[(a, lam)] - F[(b, lam)])}' for lam in (0.5, 1.0, 2.0)))
P('')
P('## 3 按题型：细节库答错的题里，只给证据段（本视频 / 别的视频）答对多少'); P('')
tasks = sorted(set(D[i]['task'] for i in ids)); tk = np.array([D[i]['task'] for i in ids])
P('| 题型 | 题数 | 细节库答对 | 细节库答错 | 其中证据段（本视频）答对 | 其中证据段（别的视频）答对 |'); P('|---|---|---|---|---|---|')
for t in tasks:
    m = tk == t
    P(f"| {t} | {int(m.sum())} | {int(d[m].sum())} | {int(w[m].sum())} | {int((w*R['只给证据段（本视频）'])[m].sum())} | {int((w*R['只给证据段（别的视频）'])[m].sum())} |")
