
"""ideation19 premise B, task 3: how much of the training pool can be answered from the answer format alone, and can format-free training sets be built?
Format-only conditional logit (one score per option, softmax over the options, shared weights) on: option-length rank (one-hot), longest / shortest,
z-scored length, letter (one-hot), yes/no question x (option is yes / option is no), word overlap with the question (Jaccard, count, z-scored).
Video-grouped 5-fold CV on the training pool; then fit on the whole pool and score validation 209 and LVBench 314."""
import json, re, random, collections, numpy as np, csv, hashlib
from scipy.optimize import minimize
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; rng = np.random.default_rng(19)
QA = json.load(open(f'{B}/data/vmt/qa_final.json')); QF = {x['id']: x for x in QA}
tok = lambda s: re.findall(r"[a-z0-9']+", s.lower())
STOP = set('the a an of to in on at is are was were be and or with for by from that this it its his her their he she they what which who how does do did video clip'.split())
YES = {'yes'}; NO = {'no'}
def isyn(x): return all(o.strip().lower().rstrip('.') in ('yes', 'no') for o in x['options'])
def feats(x):
    O = x['options']; n = len(O); L = np.array([len(o) for o in O], float); r = np.argsort(np.argsort(-L, kind='stable'), kind='stable')
    q = set(tok(x['question'])) - STOP; yn = isyn(x); F = []
    ov = []
    for i, o in enumerate(O):
        w = set(tok(o)) - STOP; ov.append((len(w & q) / max(1, len(w | q)), len(w & q)))
    ov = np.array(ov); lz = (L - L.mean()) / (L.std() + 1e-6); oz = (ov[:, 1] - ov[:, 1].mean()) / (ov[:, 1].std() + 1e-6)
    for i, o in enumerate(O):
        f = [0.0] * 4; f[min(r[i], 3)] = 1.0
        f += [float(L[i] == L.max()), float(L[i] == L.min()), lz[i]]
        let = [0.0] * 5; let[min(i, 4)] = 1.0; f += let
        ol = o.strip().lower().rstrip('.'); f += [float(yn and ol == 'yes'), float(yn and ol == 'no')]
        f += [ov[i, 0], ov[i, 1], oz[i]]; F.append(f)
    return np.array(F)
NF = len(feats(QA[0])[0])
def nll(w, D, lam=1e-2):
    tot = 0.0; g = np.zeros_like(w)
    for F, y in D:
        s = F @ w; s = s - s.max(); p = np.exp(s); p /= p.sum(); tot -= np.log(p[y] + 1e-12); g -= F[y] - p @ F
    return tot / len(D) + lam * w @ w, g / len(D) + 2 * lam * w
def fit(D): return minimize(nll, np.zeros(NF), args=(D,), jac=True, method='L-BFGS-B').x
def acc(w, D): return float(np.mean([int(np.argmax(F @ w)) == y for F, y in D]))
def chance(D): return float(np.mean([1 / len(F) for F, _ in D]))
def rule_longest(D): return float(np.mean([int(F[y, 4] == 1) / F[:, 4].sum() for F, y in D]))   # expected accuracy of 'pick a longest option'
# ---- pools
train_all = [x for x in QA if x['split'] == 'train' and x['fmt'] == 'mc']
PAIRS = []
for f in ('data/vmt/streams_train_askall.json', 'data/vmt/streams_train_extra.json'):
    L_ = json.load(open(f'{B}/{f}')); by = {s['target']: s for s in L_}; seen = set()
    for s in L_:
        if s['target'] in seen: continue
        p_ = by[s['partner']]; seen |= {s['target'], p_['target']}; PAIRS.append((s, p_))
ORDER = list(range(len(PAIRS))); random.Random(111).shuffle(ORDER)
in_streams = {q['id'] for s, p in PAIRS for st in (s, p) for q in st['qs'] if q['fmt'] == 'mc'}
used150 = {q['id'] for k in ORDER[:150] for st in PAIRS[k] for q in st['qs'] if q['fmt'] == 'mc'}
all_fmt = {q['id'] for s, p in PAIRS for st in (s, p) for q in st['qs']}
print(f'# 任务 3：只看格式的逻辑回归与训练数据去规律的可行性\n')
print(f"- qa_final.json：{len(QA)} 题，其中 split=train 的选择题 {len(train_all)} 题（{len({x['stem'] for x in train_all})} 个视频）；split=val {sum(x['split'] == 'val' for x in QA)} 题")
print(f'- ovo-111 训练流（400 条，{len(PAIRS)} 对）里的选择题 {len(in_streams)} 题（含非选择题共 {len(all_fmt)} 题）；按 m111t.py 的顺序（random.Random(111) 打乱，--val_every 50、150 次更新）前 150 对用到的选择题 {len(used150)} 题')
print('- 注：brief 写的“上一轮用了 4,966 题”在这些文件里没有对上，下面按上面三个池子分别报告')
VS = json.load(open(f'{B}/data/vmt/streams_val2.json')); BYV = {s['target']: s for s in VS}
rows = list(csv.DictReader(open(f'{B}/analysis_ovo111/read_raw/val150_perq_aug.csv'))); vsel = {}
for r_ in rows:
    if r_['id'] not in vsel or r_['is_target'] == '1': vsel[r_['id']] = r_
val = [QF[i] for i in vsel]; print(f'- 验证：val150_perq_aug.csv {len(rows)} 行，按 id 去重 {len(val)} 题')
LQ = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
lrows = list(csv.DictReader(open(f'{B}/analysis_ovo111/read_raw/lvb_perq_aug.csv'))); lvb = [dict(LQ[int(r_['id'])], stem=r_['video']) for r_ in lrows]; print(f'- LVBench：{len(lvb)} 题')
D = lambda X: [(feats(x), int(x['gt'])) for x in X]
def describe(name, X):
    n4 = [x for x in X if len(x['options']) == 4]; lg = np.mean([len(x['options'][x['gt']]) == max(len(o) for o in x['options']) for x in X])
    yn = [x for x in X if isyn(x)]; nno = sum(x['options'][x['gt']].strip().lower().rstrip('.') == 'no' for x in yn)
    let = collections.Counter(x['gt'] for x in n4)
    return f"| {name} | {len(X)} | {100 * lg:.1f}% | {len(yn)}（答“没有” {nno}） | {'/'.join(str(let[k]) for k in range(4))} |"
print('\n## 格式规律的描述\n\n| 题池 | 题数 | 正确答案是最长选项（含并列） | 有没有类题 | 正确答案字母 A/B/C/D（4 选项题） |\n|---|---|---|---|---|')
for nm, X in (('训练池 split=train', train_all), ('训练流里的选择题', [QF[i] for i in sorted(in_streams)]), ('前 150 对用到的', [QF[i] for i in sorted(used150)]), ('验证 209', val), ('LVBench 314', lvb)):
    print(describe(nm, X))
print('\n## 只看格式的逻辑回归：准确率\n\n| 训练题池 | 按视频 5 折交叉验证（训练池内） | 机会水平 | 选最长选项的期望准确率 | 验证 209 | LVBench 314 |\n|---|---|---|---|---|---|')
DV, DL = D(val), D(lvb); W = {}
for nm, X in (('训练池 split=train', train_all), ('训练流里的选择题', [QF[i] for i in sorted(in_streams)]), ('前 150 对用到的', [QF[i] for i in sorted(used150)])):
    vids = sorted({x['stem'] for x in X}); rng.shuffle(vids); fold = {v: k % 5 for k, v in enumerate(vids)}; DX = D(X); hit = []
    for k in range(5):
        tr = [d for d, x in zip(DX, X) if fold[x['stem']] != k]; te = [d for d, x in zip(DX, X) if fold[x['stem']] == k]; w = fit(tr); hit += [int(np.argmax(F @ w)) == y for F, y in te]
    w = fit(DX); W[nm] = w
    print(f'| {nm}（{len(X)}） | {100 * np.mean(hit):.1f}% | {100 * chance(DX):.1f}% | {100 * rule_longest(DX):.1f}% | {100 * acc(w, DV):.1f}%（{int(round(acc(w, DV) * len(DV)))}/{len(DV)}；机会 {100 * chance(DV):.1f}%，最长 {100 * rule_longest(DV):.1f}%） | {100 * acc(w, DL):.1f}%（{int(round(acc(w, DL) * len(DL)))}/{len(DL)}；机会 {100 * chance(DL):.1f}%，最长 {100 * rule_longest(DL):.1f}%） |')
names = ['长度名次1(最长)', '名次2', '名次3', '名次4+', '最长', '最短', '长度z', '字母A', 'B', 'C', 'D', 'E', '有没有×是有', '有没有×是没有', '重合Jaccard', '重合词数', '重合z']
print('\n- 全训练池拟合的权重：' + '，'.join(f'{a} {b:+.2f}' for a, b in zip(names, W['训练池 split=train'])))
# 验证/LVBench 上：格式模型答对的题与读段摘要读法的关系
try:
    agree = {}
    for key in ('keep2_none', 'keep2_own', 'keep2_other'):
        pred = {i: int(vsel[i][key]) for i in vsel}; agree[key] = pred
    wv = W['训练池 split=train']; fm = {x['id']: int(np.argmax(feats(x) @ wv) == x['gt']) for x in val}
    for key in agree:
        a = np.array([agree[key][i] for i in vsel]); f = np.array([fm[i] for i in vsel])
        print(f'- 验证 209，{key} 答对 {a.sum()}：格式模型也答对 {int((a & f).sum())}，格式模型答对而它答错 {int(((1 - a) & f).sum())}，它答对而格式模型答错 {int((a & (1 - f)).sum())}')
except Exception as e: print('- 验证读法对照失败', repr(e))
# ---- F8 feasibility: rotation groups and balanced resampling
norm = lambda s: ' '.join(tok(s))
def groups(X):
    G = collections.defaultdict(list)
    for x in X: G[(norm(x['question']), frozenset(norm(o) for o in x['options']))].append(x)
    return G
print('\n## F8 可行性：同一问题、同一组选项、不同视频答案不同\n')
print('| 题池 | 同问题文字出现在 ≥2 个视频的组 | 其中题数 | 同问题且同一组选项出现在 ≥2 个视频的组 | 其中正确选项不同的组 | 正确选项不同数 ≥3 | 能完整轮换（每个选项都在某个视频里正确） | 完整轮换组里的题数 |'); print('|---|---|---|---|---|---|---|---|')
for nm, X in (('训练池 split=train', train_all), ('训练池 + val 全部', [x for x in QA if x['fmt'] == 'mc'])):
    GQ = collections.defaultdict(list)
    for x in X: GQ[norm(x['question'])].append(x)
    gq = [g for g in GQ.values() if len({x['stem'] for x in g}) >= 2]
    G = groups(X); g2 = [g for g in G.values() if len({x['stem'] for x in g}) >= 2]
    gd = [g for g in g2 if len({norm(x['options'][x['gt']]) for x in g}) >= 2]; g3 = [g for g in gd if len({norm(x['options'][x['gt']]) for x in g}) >= 3]
    full = [g for g in gd if len({norm(x['options'][x['gt']]) for x in g}) == len(g[0]['options'])]
    print(f'| {nm} | {len(gq)} | {sum(len(g) for g in gq)} | {len(g2)} | {len(gd)} | {len(g3)} | {len(full)} | {sum(len(g) for g in full)} |')
    if nm.startswith('训练池 split'):
        top = sorted(GQ.items(), key=lambda kv: -len({x['stem'] for x in kv[1]}))[:8]
        print('\n  出现视频最多的问题文字（视频数 / 不同正确选项文字数 / 选项组数）：' + '；'.join(f"“{k[:60]}” {len({x['stem'] for x in g})}/{len({norm(x['options'][x['gt']]) for x in g})}/{len({frozenset(norm(o) for o in x['options']) for x in g})}" for k, g in top) + '\n')
        yn = [x for x in X if isyn(x)]; print(f"  有没有类题按问题文字分组：{len({norm(x['question']) for x in yn})} 种问题文字；同一问题文字下既有答“有”又有答“没有”的 {sum(1 for k in {norm(x['question']) for x in yn} if len({x['options'][x['gt']].strip().lower().rstrip('.') for x in yn if norm(x['question']) == k}) == 2)} 种")
# balanced resampling of the training pool
X = train_all; L4 = [x for x in X if len(x['options']) == 4 and not isyn(x)]
lng = [x for x in L4 if len(x['options'][x['gt']]) == max(len(o) for o in x['options']) and sum(len(o) == len(x['options'][x['gt']]) for o in x['options']) == 1]
oth = [x for x in L4 if x not in lng]
keep = min(len(lng), len(oth) // 3)
yn = [x for x in X if isyn(x)]; nno = sum(x['options'][x['gt']].strip().lower().rstrip('.') == 'no' for x in yn)
print('\n## 按格式平衡重采样后剩多少题（训练池 split=train）\n')
print(f'- 4 选项非“有没有”题 {len(L4)}：正确选项唯一最长 {len(lng)}，其余 {len(oth)}。要让“正确=唯一最长”降到 25%，最长组最多留 {keep} 题，共剩 {keep + len(oth)} 题（去掉 {len(lng) - keep}）')
# letter balance check after length balance
print(f'- “有没有”类 {len(yn)} 题（答“没有” {nno}）：平衡到 50/50 最多剩 {2 * min(nno, len(yn) - nno)} 题')
print(f'- 另一种做法：不丢题，改选项长度——正确选项唯一最长的 {len(lng)} 题需要把正确选项缩短或把错误选项加长；本次不评估文字改写')
# what the format model gets on the balanced set (fit on balanced, CV)
rb = list(oth) + list(np.array(lng, dtype=object)[rng.choice(len(lng), keep, replace=False)])
vids = sorted({x['stem'] for x in rb}); rng.shuffle(vids); fold = {v: k % 5 for k, v in enumerate(vids)}; DX = D(rb); hit = []
for k in range(5):
    tr = [d for d, x in zip(DX, rb) if fold[x['stem']] != k]; te = [d for d, x in zip(DX, rb) if fold[x['stem']] == k]; w = fit(tr); hit += [int(np.argmax(F @ w)) == y for F, y in te]
wb = fit(DX); print(f'- 平衡后（{len(rb)} 题）格式模型按视频 5 折交叉验证 {100 * np.mean(hit):.1f}%（机会 {100 * chance(DX):.1f}%）；用它打验证 209 {100 * acc(wb, DV):.1f}%，LVBench {100 * acc(wb, DL):.1f}%')
print('ALL_DONE')

