
import json, glob, csv, numpy as np
def load(f): return {r['id']: r for r in (json.loads(l) for l in open(f)) if r.get('kind') == 'q'}
D = {}
for f in sorted(glob.glob('results/r113/lvb/*.jsonl')): D.update(load(f))
S = load('results/r118/eval/L_final_lvb.jsonl')
W = {int(r['qid']): r for r in csv.DictReader(open('results/r108/a108_perq.csv')) if r['set'] == 'lvb' and r['storage'] == '30s'}
Q = {}
for l in open('data/lvb_full_stream.jsonl'):
    x = json.loads(l); Q[x['id']] = x
ids = sorted(set(D) & set(S)); P = print
am = lambda v: int(np.argmax(v))
def lp(v, g): v = np.array(v, float); v = v - v.max(); return float(v[g] - np.log(np.exp(v).sum()))
rec = []
for i in ids:
    g = D[i]['gt']; s = S[i]['lg']
    rec.append(dict(id=i, task=D[i]['task'], gt=g, d=am(D[i]['lg']['carved_none']) == g, w=float(W[i]['K_own']) == 1, wo=float(W[i]['K_other']) == 1,
                    own=am(s['own@o0']), oth=am(s['other@o0']), non=am(s['none@o0']), n_ev=S[i]['n_ev'], nseg=len(S[i]['segs']),
                    dl_own=lp(s['own@o0'], g) - lp(s['none@o0'], g), dl_oth=lp(s['other@o0'], g) - lp(s['none@o0'], g),
                    span=Q[i].get('ev_b', 0) - Q[i].get('ev_a', 0) if isinstance(Q[i].get('ev_a'), (int, float)) else -1))
A = [r for r in rec if (not r['d']) and r['w']]
lost = [r for r in A if r['own'] != r['gt']]; got = [r for r in A if r['own'] == r['gt']]
P('# 读取这一环丢掉的题（LVBench，原选项顺序，零 GPU）'); P('')
P(f'- 细节库答错且 WeMM（位置已知，30 秒不合并）答对：{len(A)} 题；其中 Qwen 读证据段（ovo-118 只训 LoRA）答对 {len(got)}，答错 {len(lost)}'); P('')
P('## 1 按题型'); P(''); P('| 题型 | 细节库错且 WeMM 对 | Qwen 读本段答对 | Qwen 读别的视频的段答对 | 只给问题答对 |'); P('|---|---|---|---|---|')
for t in sorted(set(r['task'] for r in rec)):
    a = [r for r in A if r['task'] == t]
    P(f"| {t} | {len(a)} | {sum(r['own']==r['gt'] for r in a)} | {sum(r['oth']==r['gt'] for r in a)} | {sum(r['non']==r['gt'] for r in a)} |")
P(''); P('## 2 按证据长度（30 秒段数）'); P(''); P('| 证据段数 | 题数 | Qwen 读本段答对 | 别的视频的段答对 |'); P('|---|---|---|---|')
for lab, f in (('1 段', lambda n: n == 1), ('2–3 段', lambda n: 2 <= n <= 3), ('4–8 段', lambda n: 4 <= n <= 8), ('超过 8 段', lambda n: n > 8)):
    a = [r for r in A if f(r['n_ev'])]
    P(f"| {lab} | {len(a)} | {sum(r['own']==r['gt'] for r in a)} | {sum(r['oth']==r['gt'] for r in a)} |")
P(''); P('## 3 答错的那些题里，片段有没有改变答案'); P('')
same = sum(r['own'] == r['non'] for r in lost); same_o = sum(r['own'] == r['oth'] for r in lost)
P(f"- 答错的 {len(lost)} 题：读本段选的选项与“只给问题”相同 {same} 题，不同 {len(lost)-same} 题；与“读别的视频的段”相同 {same_o} 题")
P(f"- 正确选项的对数概率，读本段 − 只给问题：答错的题平均 {np.mean([r['dl_own'] for r in lost]):+.2f}（其中上升的 {sum(r['dl_own']>0 for r in lost)} 题），答对的题平均 {np.mean([r['dl_own'] for r in got]):+.2f}；读别的视频的段 − 只给问题：答错的题 {np.mean([r['dl_oth'] for r in lost]):+.2f}，答对的题 {np.mean([r['dl_oth'] for r in got]):+.2f}")
allr = rec
P(f"- 对照（全部 314 题）：读本段 − 只给问题 平均 {np.mean([r['dl_own'] for r in allr]):+.2f}，读别的视频的段 {np.mean([r['dl_oth'] for r in allr]):+.2f}")
P(''); P('## 4 抽样原题（答错的题，按题型轮流取）'); P('')
rng = np.random.default_rng(0); bytask = {}
for r in lost: bytask.setdefault(r['task'], []).append(r)
pick = []
for t in bytask: rng.shuffle(bytask[t])
k = 0
while len(pick) < 30 and any(bytask.values()):
    for t in list(bytask):
        if bytask[t] and len(pick) < 30: pick.append(bytask[t].pop())
for r in pick:
    q = Q[r['id']]; L = 'ABCD'
    P(f"- [{r['task']}｜证据 {r['n_ev']} 段] {q['question']}  选项：" + '；'.join(f"{L[j]}. {o}" for j, o in enumerate(q['options'])) + f"  正确 {L[r['gt']]}，读本段选 {L[r['own']]}，只给问题选 {L[r['non']]}")
P(''); P('## 5 抽样原题（答对的题）'); P('')
for r in got[:12]:
    q = Q[r['id']]; L = 'ABCD'
    P(f"- [{r['task']}｜证据 {r['n_ev']} 段] {q['question']}  选项：" + '；'.join(f"{L[j]}. {o}" for j, o in enumerate(q['options'])) + f"  正确 {L[r['gt']]}，只给问题选 {L[r['non']]}")
