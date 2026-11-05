import json, glob, numpy as np, csv
L = 'ABCDE'; rng = np.random.default_rng(0)
CFG = [('m16', 16, 512), ('m64', 64, 320), ('m128', 128, 64), ('rec16', 16, 512), ('rec64', 64, 320)]
def load(d):
    R = {}
    for f in sorted(glob.glob(d + '/part*.jsonl')):
        for l in open(f): x = json.loads(l); R.setdefault(x['qid'], x)
    return R
def acc(x, c, d): v = x['res'][d].get(c); return None if not isinstance(v, list) else float(int(np.argmax(v)) == L.index(x['answer']))
def ci(per):
    per = np.array(per); bs = [rng.choice(per, len(per)).mean() for _ in range(2000)]; return f'{per.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
def paired(R, a, b):
    per = [np.mean(xs) for q in R for xs in [[acc(R[q], a, d) - acc(R[q], b, d) for d in R[q]['res'] if acc(R[q], a, d) is not None and acc(R[q], b, d) is not None]] if xs]
    return ci(per) if per else None
rows = []
for name, m, cap in CFG:
    R = load(f'results/evm_{name}')
    if not R: print('==', name, 'no results'); continue
    pos = [(q, d) for q in R for d in R[q]['res']]; mean = lambda c: np.mean([v for v in (acc(R[q], c, d) for q, d in pos) if v is not None])
    ne = [R[q]['res'][d]['n'] for q, d in pos]
    print(f'== {m} tokens per unit x 4 = {4 * m} memory tokens + raw {cap} (total {4 * m + cap}); questions {len(R)}')
    print(f"   unit error on its chunk's details: all chunks {np.mean([x['unit_error_mean'] for x in ne if x['unit_error_mean'] is not None]):.3f}, evidence chunks {np.mean([x['unit_error_evidence'] for x in ne if x['unit_error_evidence'] is not None]):.3f}")
    for c in ['full KV', 'window only', 'memory', f'raw {cap}', f'memory + raw {cap}', 'raw 576', f'raw {cap} without evidence details', f'memory + raw {cap} without evidence details', 'raw 576 without evidence details', f'other video memory + raw {cap} without evidence details']:
        print(f'   {c:60s} {mean(c):.3f}')
    comp = [(f'memory + raw {cap}', 'raw 576'), (f'memory + raw {cap}', f'raw {cap}'), (f'memory + raw {cap} without evidence details', 'raw 576 without evidence details'),
            (f'memory + raw {cap} without evidence details', f'raw {cap} without evidence details'), (f'memory + raw {cap} without evidence details', f'other video memory + raw {cap} without evidence details'), ('memory', 'window only')]
    row = dict(config=f'{m}x4 + raw {cap}', questions=len(R), memory=round(mean('memory'), 4), mem_plus_raw=round(mean(f'memory + raw {cap}'), 4), raw576=round(mean('raw 576'), 4))
    for a_, b_ in comp:
        s = paired(R, a_, b_); print(f'   {a_} minus {b_}: {s}'); row[f'{a_} minus {b_}'.replace(str(cap), 'cap')] = s
    rows.append(row)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'config', k))
with open('results/evm_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
def cross(a, b, ca, cb=None):
    A, B = load(f'results/evm_{a}'), load(f'results/evm_{b}'); cb = cb or ca
    per = []
    for q in set(A) & set(B):
        xs = [acc(A[q], ca, d) - acc(B[q], cb, d) for d in A[q]['res'] if d in B[q]['res'] and acc(A[q], ca, d) is not None and acc(B[q], cb, d) is not None]
        if xs: per.append(np.mean(xs))
    if per: print(f'{a} [{ca}] minus {b} [{cb}]: {ci(per)} (n={len(per)})')
print('== reconstruction-trained minus QA-only-trained, same configuration')
for a, b, cap in [('rec16', 'm16', 512), ('rec64', 'm64', 320)]:
    for c in [f'memory + raw {cap}', f'memory + raw {cap} without evidence details', 'memory']: cross(a, b, c)
