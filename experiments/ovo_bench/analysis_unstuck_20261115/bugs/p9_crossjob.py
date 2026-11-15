
import json, glob, numpy as np, itertools
R = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results'
def rows(pat): return {r['id']: r for f in sorted(glob.glob(pat)) for r in map(json.loads, open(f)) if r.get('kind') == 'q'}
A = {'r113': (rows(f'{R}/r113/lvb/*.jsonl'), 'carved_none'), 'r116': (rows(f'{R}/r116/lvb/*.jsonl'), 'carved_none'), 'r123': (rows(f'{R}/r123/lvb/*.jsonl'), 'r0@o0'), 'r123b': (rows(f'{R}/r123/lvb_b/*.jsonl'), 'r0@o0')}
ids = sorted(A['r123'][0]); ok = {n: np.array([int(np.argmax(Q[i]['lg'][k])) == Q[i]['gt'] for i in ids]) for n, (Q, k) in A.items()}; ch = {n: np.array([int(np.argmax(Q[i]['lg'][k])) for i in ids]) for n, (Q, k) in A.items()}
print('detail store alone, original option order, same configuration in four jobs: right =', {n: int(v.sum()) for n, v in ok.items()})
for a, b in itertools.combinations(A, 2):
    md = max(max(abs(x - y) for x, y in zip(A[a][0][i]['lg'][A[a][1]], A[b][0][i]['lg'][A[b][1]])) for i in ids)
    print(f'  {a} vs {b}: chosen letter differs on {int((ch[a] != ch[b]).sum())} questions; right/wrong differs on {int((ok[a] != ok[b]).sum())}; max letter-score difference {md:.3f}')
def avg(Q, w):
    out = []
    for i in ids:
        S = np.zeros(4)
        for k in range(4):
            sc = Q[i]['lg'][f'{w}@o{k}']
            for j in range(4): S[j] += sc[(j - k) % 4]
        out.append(int(np.argmax(S)) == Q[i]['gt'])
    return np.array(out)
for w in ('r0', 'W1:own', 'W1:other'):
    x, y = avg(A['r123'][0], w), avg(A['r123b'][0], w); print(f'order-averaged {w}: r123 {int(x.sum())} vs r123b {int(y.sum())}; right/wrong differs on {int((x != y).sum())} questions')
w113 = ~ok['r113']; w123 = ~avg(A['r123'][0], 'r0'); print('"detail store wrong" set: ovo-122 definition (r113, original order)', int(w113.sum()), '| complement-analysis definition (r123, order-averaged)', int(w123.sum()), '| in both', int((w113 & w123).sum()), '| only first', int((w113 & ~w123).sum()), '| only second', int((~w113 & w123).sum()))
# rerun noise of training: ovo-118 arm L vs ovo-122 L_100 (same data, seed, settings)
a = {r['id']: r for r in map(json.loads, open(f'{R}/r118/eval/L_final_lvb.jsonl')) if r.get('kind') == 'q'}; b = {r['id']: r for r in map(json.loads, open(f'{R}/r122/eval/L_100_lvb.jsonl')) if r.get('kind') == 'q'}
def avg2(Q, w): 
    out = []
    for i in ids:
        S = np.zeros(4)
        for k in range(4):
            sc = Q[i]['lg'][f'{w}@o{k}']
            for j in range(4): S[j] += sc[(j - k) % 4]
        out.append(int(np.argmax(S)) == Q[i]['gt'])
    return np.array(out)
for w in ('own', 'other'): x, y = avg2(a, w), avg2(b, w); print(f'same training twice (ovo-118 L vs ovo-122 L 100%), evidence-only {w}: {int(x.sum())} vs {int(y.sum())}; right/wrong differs on {int((x != y).sum())} questions')
