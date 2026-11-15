
import json, glob, os, csv, sys, numpy as np, collections, importlib.util, re
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results'
def rows(pat): return [r for f in sorted(glob.glob(pat)) for r in map(json.loads, open(f)) if r.get('kind') == 'q']
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}; QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
# reference: under order k the presented options are options[k:] + options[:k]; original option j sits at presented position (j - k) % n
def ref_avg(lg, w, n):
    S = np.zeros(n)
    for k in range(n):
        sc = np.asarray(lg[f'{w}@o{k}'], float)[:n]
        for j in range(n): S[j] += sc[(j - k) % n]
    return S
def ref_right(r, w, n=None, gt=None, mode='sum'):
    n = n or r.get('n_opt', 4); gt = r['gt'] if gt is None else gt; lg = r['lg']
    if mode == 'o0': return int(int(np.argmax(lg[f'{w}@o0'][:n])) == gt)
    if mode == 'sum': return int(int(np.argmax(ref_avg(lg, w, n))) == gt)
    if mode == 'lsm':    # log-softmax per order before summing
        S = np.zeros(n)
        for k in range(n):
            sc = np.asarray(lg[f'{w}@o{k}'], float)[:n]; sc = sc - np.log(np.exp(sc - sc.max()).sum()) - sc.max()
            for j in range(n): S[j] += sc[(j - k) % n]
        return int(int(np.argmax(S)) == gt)
    if mode == 'mean_per_order': return float(np.mean([int(np.argmax(lg[f'{w}@o{k}'][:n])) == (gt - k) % n for k in range(n)]))
# the scripts' own functions, copied verbatim
def right_an118(r, w):
    n = r['n_opt']; s = np.zeros(n)
    for k in range(n):
        sc = r['lg'][f'{w}@o{k}']
        for p in range(n): s[(p + k) % n] += sc[p]
    return int(int(np.argmax(s)) == r['gt'])
def right_an123(r, key):
    S = np.zeros(4)
    for k in range(4): sc = np.array(r['lg'][f'{key}@o{k}'], float); S += sc[[(j - k) % 4 for j in range(4)]]
    return float(np.argmax(S) == r['gt'])
def right_cross(lg, w, gt):
    ks = sorted(int(k.split('@o')[1]) for k in lg if k.startswith(w + '@o')); n = len(lg[f'{w}@o0']); tot = np.zeros(n)
    for k in ks: sc = np.array(lg[f'{w}@o{k}'], float); tot += np.array([sc[(i - k) % n] for i in range(n)])
    return float(int(np.argmax(tot)) == gt)
def tab(name, Q, ws, n=None):
    for w in ws:
        if f'{w}@o0' not in Q[0]['lg']: continue
        full = all(f'{w}@o{k}' in r['lg'] for r in Q for k in range(n or r.get('n_opt', 4)))
        o0 = sum(ref_right(r, w, n, mode='o0') for r in Q)
        if full: print(f"  {name:22s} {w:16s} n={len(Q)} orig-order {o0:4d} | order-avg(sum) {sum(ref_right(r, w, n) for r in Q):4d} | order-avg(log-softmax) {sum(ref_right(r, w, n, mode='lsm') for r in Q):4d} | mean over single orders {sum(ref_right(r, w, n, mode='mean_per_order') for r in Q):6.1f}")
        else: print(f"  {name:22s} {w:16s} n={len(Q)} orig-order {o0:4d} | (only order 0 saved)")
# ---------------- ground truth consistency
D123 = rows(f'{R}/r123/lvb/*.jsonl'); D123b = rows(f'{R}/r123/lvb_b/*.jsonl'); S118 = rows(f'{R}/r118/eval/L_final_lvb.jsonl'); D113 = rows(f'{R}/r113/lvb/*.jsonl'); D116 = rows(f'{R}/r116/lvb/*.jsonl')
for nm, Q in (('r123', D123), ('r123b', D123b), ('r118 L_final', S118), ('r113', D113), ('r116', D116)):
    ids = [r['id'] for r in Q]; print(f'{nm}: {len(Q)} rows, distinct ids {len(set(ids))}, gt == lvb_full_stream gt for all: {all(r["gt"] == QALL[r["id"]]["gt"] for r in Q)}, videos {len({r["video"] for r in Q})}')
V118 = rows(f'{R}/r118/eval/L_final_val.jsonl'); print(f'r118 val: {len(V118)} rows, gt == qa_final gt: {all(r["gt"] == QF[r["id"]]["gt"] for r in V118)}, n_opt == len(options): {all(r["n_opt"] == len(QF[r["id"]]["options"]) for r in V118)}, n_opt dist {dict(collections.Counter(r["n_opt"] for r in V118))}')
print('gt letter distribution LVBench 314:', dict(sorted(collections.Counter(QALL[r['id']]['gt'] for r in D123).items())), '| val 209:', dict(sorted(collections.Counter(r['gt'] for r in V118).items())))
# ---------------- implementations agree?
d1 = sum(right_an118(r, w) != ref_right(r, w) for r in S118 + V118 for w in ('own', 'other', 'none')); d2 = sum(right_an123(r, w) != ref_right(r, w, 4) for r in D123 for w in ('r0', 'W1:own', 'W1:other', 'W2:own', 'W2:other'))
d3 = sum(right_cross(r['lg'], w, r['gt']) != ref_right(r, w, 4) for r in D123 for w in ('r0', 'W1:own')) + sum(right_cross(r['lg'], w, r['gt']) != ref_right(r, w) for r in S118 for w in ('own', 'other', 'none'))
print('disagreements with the reference mapping: an118/an119/an122.right', d1, '| an123.right', d2, '| cross_avg.avg_right', d3)
# ---------------- headline numbers
print('LVBench 314, in system (ovo-123):'); tab('r123', D123, ('r0', 'W1:own', 'W1:other', 'W2:own', 'W2:other', 'masked_none', 'masked_W1:own', 'masked_W1:other', 'masked_W2:own', 'masked_W2:other', 'g0.2:W1:own', 'g0.2:W1:other'), 4)
tab('r123b', D123b, ('r0', 'W1:own', 'W1:other', 'g0.1:W1:own', 'g0.1:W1:other', 'g0.2:W1:own', 'g0.2:W1:other', 'g0.4:W1:own', 'g0.4:W1:other'), 4)
print('  r113 carved_none orig-order', sum(int(np.argmax(r['lg']['carved_none'])) == r['gt'] for r in D113), '| r116 carved_none', sum(int(np.argmax(r['lg']['carved_none'])) == r['gt'] for r in D116), '| r116 qonly', sum(int(np.argmax(r['lg']['qonly'])) == r['gt'] for r in D116))
print('LVBench 314, offline evidence-only (ovo-118 L):'); tab('r118 L_final', S118, ('none', 'own', 'other')); tab('r118 step0', rows(f'{R}/r118/eval/step0_lvb.jsonl'), ('none', 'own', 'other'))
print('Validation 209 (ovo-118):'); tab('r118 L_final val', V118, ('none', 'own', 'other')); tab('r118 step0 val', rows(f'{R}/r118/eval/step0_val.jsonl'), ('none', 'own', 'other'))
print('ovo-121 (a = evidence at front; aoth = other video at front; b = evidence unmerged at original slots; d = merged evidence groups in place; own/other/swap = all groups):')
for W_ in ('L', 'D', 'Dft'):
    tab(f'r121 {W_} lvb', rows(f'{R}/r121/eval/{W_}_lvb_part*.jsonl'), ('none', 'a', 'aoth', 'b', 'd', 'own', 'other', 'swap')); tab(f'r121 {W_} val', rows(f'{R}/r121/eval/{W_}_val_part*.jsonl'), ('none', 'a', 'aoth', 'b', 'own', 'other', 'swap'))
print('ovo-119 N0 (ordinary softmax; nsh = question only at shifted position; ownU = unmerged):'); tab('r119 N0 lvb', rows(f'{R}/r119/eval/N0_lvb.jsonl'), ('none', 'nsh', 'own', 'other', 'swap', 'ev', 'ownU', 'otherU', 'swapU')); tab('r119 N0 val', rows(f'{R}/r119/eval/N0_val.jsonl'), ('none', 'nsh', 'own', 'other', 'swap', 'ev'))
tab('r119 GQ lvb', rows(f'{R}/r119/eval/GQ_lvb.jsonl'), ('none', 'nsh', 'own', 'other', 'swap', 'ev'))
print('ovo-122:'); 
for t in ('L_25', 'L_50', 'L_100', 'PC_25', 'PC_50', 'PC_100'): tab(f'r122 {t} lvb', rows(f'{R}/r122/eval/{t}_lvb.jsonl'), ('none', 'own', 'other'))
# ---------------- letter preference: which presented position is chosen
def chosen(Q, w, n=4):
    c = collections.Counter()
    for r in Q:
        for k in range(n):
            if f'{w}@o{k}' in r['lg']: c[int(np.argmax(r['lg'][f'{w}@o{k}'][:n]))] += 1
    tot = sum(c.values()); return {('ABCD'[p]): round(c[p] / tot, 3) for p in range(n)}
print('share of reads choosing each presented letter (all 4 orders pooled; uniform truth would be 0.25 each):')
print('  r123 r0', chosen(D123, 'r0'), '| W1:own', chosen(D123, 'W1:own'), '| masked_none', chosen(D123, 'masked_none')); print('  r118 none', chosen(S118, 'none'), '| own', chosen(S118, 'own'), '| other', chosen(S118, 'other'))
