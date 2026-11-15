
import json, glob, csv, numpy as np
rng = np.random.default_rng(0)
def load(f): return {r['id']: r for r in (json.loads(l) for l in open(f)) if r.get('kind') == 'q'}
D = {}
for f in sorted(glob.glob('results/r113/lvb/*.jsonl')): D.update(load(f))
S = load('results/r118/eval/L_final_lvb.jsonl')
W = {}
for r in csv.DictReader(open('results/r108/a108_perq.csv')):
    if r['set'] == 'lvb': W[(int(r['qid']), r['storage'])] = r
ids = sorted(set(D) & set(S)); vids = np.array([D[i]['video'] for i in ids]); uv = sorted(set(vids))
def right(lg, gt): return float(int(np.argmax(lg)) == gt)
d = np.array([right(D[i]['lg']['carved_none'], D[i]['gt']) for i in ids]); w = 1 - d
so = np.array([right(S[i]['lg']['own@o0'], S[i]['gt']) for i in ids]); sx = np.array([right(S[i]['lg']['other@o0'], S[i]['gt']) for i in ids])
def ci(x):
    per = {v: x[vids == v].sum() for v in uv}; b = [sum(per[v] for v in rng.choice(uv, len(uv))) for _ in range(4000)]
    return f"{x.sum():+.0f} [{np.percentile(b, 2.5):+.0f}, {np.percentile(b, 97.5):+.0f}]"
P = print
P('## 4 上限参照：WeMM 向量直接比相似度（ovo-108 逐题结果，不经过 Qwen）'); P('')
P('| WeMM 读法 | 存法 | 本视频答对 | 别的视频答对 | 细节库答错的 159 题里：本视频 / 别的视频答对 | 本视频 − 别的视频 [95% 区间] | 细节库答对的 155 题里：本视频 / 别的视频答对 |'); P('|---|---|---|---|---|---|---|')
for key, lab in (('K', '位置已知：与证据重叠的组里取最大'), ('U1', '位置未知：所有组里取最大')):
    for st in ('30s', '30s_merged', '60s'):
        a = np.array([float(W[(i, st)][key + '_own']) for i in ids]); b = np.array([float(W[(i, st)][key + '_other']) for i in ids])
        P(f'| {lab} | {st} | {a.sum():.0f} | {b.sum():.0f} | {(w*a).sum():.0f} / {(w*b).sum():.0f} | {ci(w*(a-b))} | {(d*a).sum():.0f} / {(d*b).sum():.0f} |')
P('')
a = np.array([float(W[(i, '30s')]['K_own']) for i in ids])
P(f"- 细节库答错的 159 题里：WeMM（位置已知，30 秒不合并）答对的题中，ovo-118 只给证据段（本视频）也答对 {int(((w*a)>0.5).astype(float).dot(so))}，别的视频的段答对 {int(((w*a)>0.5).astype(float).dot(sx))}（WeMM 答对 {int(((w*a)>0.5).sum())} 题）")
P(f"- 细节库答错且 WeMM 答对、但 ovo-118 证据段读错的题：{int((((w*a)>0.5).astype(float)*(1-so)).sum())}")
