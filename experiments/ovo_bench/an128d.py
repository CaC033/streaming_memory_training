"""ovo-128 addendum summary (narrowed by the lead, 2026-11-16): results/r128/diag/<tag>/*.jsonl (m128d.py) -> results/r128/an128d_out.md.
Validation: one row per question id (an116.py rule: the asking in the stream whose target video is the question's own video, else the first);
intervals: bootstrap over the questions' source videos, seed 128, 5,000 draws. Training streams: every question instance (asking) counted.
"Longest option" = the ovo-111 analysis's answer prior (analysis_ovo111/devil): the correct option is the character-longest one (ties count);
also given: the deterministic rule "pick the first longest option"."""
import json, os, glob, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r128'; L = []; P = L.append
f3 = lambda t: f'{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]'
QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
def right(lg, gt, w, avg, n=4):
    if not avg: return int(int(np.argmax(lg[f'{w}@o0'])) == gt)
    s = np.zeros(n)
    for k in range(n):
        sc = lg[f'{w}@o{k}']
        for p in range(n): s[(p + k) % n] += sc[p]
    return int(int(np.argmax(s)) == gt)
def anymax(i): Ls = [len(o) for o in QF[i]['options']]; return int(Ls[QF[i]['gt']] == max(Ls))
def firstmax(i): Ls = [len(o) for o in QF[i]['options']]; return int(Ls.index(max(Ls)) == QF[i]['gt'])
def load(tag):
    Q, SR, A = {}, [], []
    for f in sorted(glob.glob(f'{R}/diag/{tag}/*.jsonl')):
        for r in map(json.loads, open(f)):
            if r['kind'] == 'q': Q.setdefault(r['id'], []).append(r); A.append(r)
            else: SR.append(r)
    return Q, SR, A
def evalq(tag):
    Q = {}
    for f in sorted(glob.glob(f'{R}/eval/val_{tag}/*.jsonl')):
        for r in map(json.loads, open(f)):
            if r['kind'] == 'q': Q.setdefault(r['id'], []).append(r)
    return {i: next((r for r in rs if r.get('is_target') == 1), rs[0]) for i, rs in sorted(Q.items())}
P('# ovo-128 补充：只读不训的检查（an128d.py 输出）'); P('')
P('片段都是预先计算时在视频流里、从该段结束时的状态写出的（写入端 = B2 投影层 + ovo-126 的 LoRA）。“本” = 本条流自己的段写出的条目；“别” = 同一位置、同一视频流状态下用配对流的段写出的条目。“遮掉细节库” = 只留提示前缀和最近窗口（约最后 40 秒的画面）以及视频流末尾的状态。'); P('')
# ---------------- A: masked, constant gates
P('## A 遮掉细节库，片段区单独 softmax × 固定门（20 条验证流）'); P('')
for tag, nm in (('matched', '匹配预算'), ('k8', '8K')):
    Q, SR, A = load(tag)
    if not Q: continue
    Q1 = {i: next((r for r in rs if r.get('is_target') == 1), rs[0]) for i, rs in sorted(Q.items())}; ids = list(Q1); stems = sorted(set(Q1[i]['stem'] for i in ids)); cl = np.array([stems.index(Q1[i]['stem']) for i in ids]); DR = np.random.default_rng(128).integers(0, len(stems), (5000, len(stems)))
    def bt(d): d = np.asarray(d, float); pv = np.bincount(cl, weights=d, minlength=len(stems)); b = pv[DR].sum(1); return d.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5)
    sm = [s['smoke'] for s in SR if s.get('smoke')]
    P(f"### {nm}：{len(SR)} 条流，{len(A)} 次提问 → 去重 {len(ids)} 题（{len(stems)} 个源视频聚类）；作业 {'、'.join(sorted(set(s['job'] for s in SR)))}，GPU {'、'.join(sorted(set(s['gpu'].replace('NVIDIA ', '') for s in SR)))}"); P('')
    if sm: P(f"检查（作业第一条流）：遮掉细节库、门为 0 时带片段区的读数与不放片段逐位相同 {sum(s['masked_gate0_equals_masked_none'] for s in sm)}/{len(sm)}；不遮时不放片段的读数与预先计算时存的逐位相同 {sum(s['full_none_equals_stored'] for s in sm)}/{len(sm)}。"); P('')
    P('| 计分 | 固定门 | 不放片段 | 本 | 别 | 本 − 不放 | 本 − 别 | 本对别错 / 本错别对 |'); P('|---|---|---|---|---|---|---|---|')
    for avg, title in ((False, '原选项顺序'), (True, '各种选项顺序分数相加')):
        for c in (0.2, 1.0):
            X = {k: np.array([right(Q1[i]['lg'], Q1[i]['gt'], k, avg, Q1[i]['n']) for i in ids]) for k in ('m_none', f'm_g{c}:own', f'm_g{c}:other')}; a, b, z = X[f'm_g{c}:own'], X[f'm_g{c}:other'], X['m_none']
            P(f"| {title} | {c} | {z.sum()} | {a.sum()} | {b.sum()} | {f3(bt(a - z))} | {f3(bt(a - b))} | {int(((a == 1) & (b == 0)).sum())} / {int(((a == 0) & (b == 1)).sum())} |")
    P('')
P('对照（LVBench 314 题，遮掉细节库，原选项顺序）：ovo-127 用同一个 softmax 读，不放片段 89、本 102、别 85（本 − 别 +17 [+4, +31]）；ovo-128 用训出的门读，不放片段 90、本 86、别 85。'); P('')
# ---------------- B: how many questions need no memory
P('## B 不靠片段、不靠细节库能答对多少（原选项顺序）'); P('')
P('“只给问题” = 全新的提示前缀后面直接接问题，没有任何视频；“遮掉细节库、不放片段” = 没有细节库、没有片段，只有最近约 40 秒的画面和视频流末尾的状态；“完整系统、不放片段” = 细节库在、片段区不放。“正确答案是最长选项” = ovo-111 分析里的答案先验（并列最长也算）；“总是选第一个最长的选项” = 把它当成一个固定规则时的答对数。'); P('')
P('| 数据 | 题数 | 只给问题 | 遮掉细节库、不放片段 | 完整系统、不放片段 | 正确答案是最长选项 | 总是选第一个最长的选项 |'); P('|---|---|---|---|---|---|---|')
for tag, nm in (('matched', '验证，匹配预算（去重）'), ('k8', '验证，8K（去重）')):
    Q, SR, A = load(tag)
    if not Q: continue
    Q1 = {i: next((r for r in rs if r.get('is_target') == 1), rs[0]) for i, rs in sorted(Q.items())}; ids = list(Q1); EV = evalq(tag); c = lambda w: sum(right(Q1[i]['lg'], Q1[i]['gt'], w, False, Q1[i]['n']) for i in ids)
    P(f"| {nm} | {len(ids)} | {c('f_none')} | {c('m_none')} | {sum(right(EV[i]['lg'], EV[i]['gt'], 'r0', False, EV[i]['n']) for i in ids) if EV else '–'} | {sum(anymax(i) for i in ids)} | {sum(firstmax(i) for i in ids)} |")
    if tag == 'matched': P(f"| 验证，匹配预算（全部提问） | {len(A)} | {sum(right(r['lg'], r['gt'], 'f_none', False, r['n']) for r in A)} | {sum(right(r['lg'], r['gt'], 'm_none', False, r['n']) for r in A)} | – | {sum(anymax(r['id']) for r in A)} | {sum(firstmax(r['id']) for r in A)} |")
Q, SR, A = load('train')
if A:
    full_none = 0
    for f in sorted(glob.glob(f'{R}/logs/m128s_*.out') + glob.glob(f'{R}/logs/m128p_*.out')):
        out = None; seen = {}
        for l in open(f, errors='ignore'):
            if l.startswith('WRITE SIDE'): out = l.split(' out ')[1].split()[0].split('/pre/')[1]
            elif l.startswith('STREAM ') and out == 'train': r = json.loads(l[7:]); seen[r['target']] = r['right']['none']
        full_none += sum(seen.values())
    P(f"| 训练流（前 50 对，全部提问） | {len(A)} | {sum(right(r['lg'], r['gt'], 'f_none', False, r['n']) for r in A)} | {sum(right(r['lg'], r['gt'], 'm_none', False, r['n']) for r in A)} | {full_none} | {sum(anymax(r['id']) for r in A)} | {sum(firstmax(r['id']) for r in A)} |")
    Q1 = {i: next((r for r in rs if r.get('is_target') == 1), rs[0]) for i, rs in sorted(Q.items())}; ids = list(Q1)
    P(f"| 训练流（去重） | {len(ids)} | {sum(right(Q1[i]['lg'], Q1[i]['gt'], 'f_none', False, Q1[i]['n']) for i in ids)} | {sum(right(Q1[i]['lg'], Q1[i]['gt'], 'm_none', False, Q1[i]['n']) for i in ids)} | – | {sum(anymax(i) for i in ids)} | {sum(firstmax(i) for i in ids)} |")
    P(''); P(f"训练流这一行的作业 {'、'.join(sorted(set(s['job'] for s in SR)))}，GPU {'、'.join(sorted(set(s['gpu'].replace('NVIDIA ', '') for s in SR)))}。")
P(''); P('对照（LVBench 314 题，原选项顺序）：只给问题 86（ovo-126）；遮掉细节库、不放片段 90；完整系统、不放片段 160；正确答案是最长选项 147（ovo-111 的分析）。'); P('')
open(f'{R}/an128d_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
