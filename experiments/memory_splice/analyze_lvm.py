import json, glob, numpy as np, csv, collections
L = 'ABCD'; rng = np.random.default_rng(0)
R = {}
for f in sorted(glob.glob('results/lvm/part*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'q': R.setdefault(x['uid'], x)
Q = list(R.values()); vids = sorted({x['video'] for x in Q}); print('questions', len(Q), 'videos', len(vids))
def acc(x, c): v = x['res'].get(c); return None if v is None else float(int(np.argmax(v)) == L.index(x['answer']))
def vboot(a, b):
    byv = collections.defaultdict(list)
    for x in Q:
        u, w = acc(x, a), acc(x, b)
        if u is not None and w is not None: byv[x['video']].append(u - w)
    vs = list(byv); tot = np.array([sum(byv[v]) for v in vs]); cnt = np.array([len(byv[v]) for v in vs])
    bs = [];
    for _ in range(2000):
        i = rng.integers(0, len(vs), len(vs)); bs.append(tot[i].sum() / cnt[i].sum())
    return f'{tot.sum() / cnt.sum():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
conds = sorted({c for x in Q for c in x['res']}, key=lambda c: (':' in c, c))
rows = []
for c in conds:
    v = [acc(x, c) for x in Q]; v = [t for t in v if t is not None]; print(f'{c:70s} {np.mean(v):.3f}  (n={len(v)})'); rows.append(dict(condition=c, accuracy=round(float(np.mean(v)), 4), n=len(v)))
print('== paired, video bootstrap')
for c in conds:
    if ': memory + raw' in c:
        cap = c.split('raw ')[-1]
        for b in ['raw 4096', f'raw {cap}']:
            s = vboot(c, b); print(f'   {c} minus {b}: {s}'); rows.append(dict(condition=f'{c} minus {b}', diff=s))
    if c.endswith(': memory'):
        s = vboot(c, 'window only'); print(f'   {c} minus window only: {s}'); rows.append(dict(condition=f'{c} minus window only', diff=s))
print('== by question type (raw 4096 vs best memory config)')
types = sorted({x['qtype'] if isinstance(x['qtype'], str) else '/'.join(x['qtype']) for x in Q})
for t in types:
    sub = [x for x in Q if (x['qtype'] if isinstance(x['qtype'], str) else '/'.join(x['qtype'])) == t]
    line = f'   {t:30s} n={len(sub):4d} raw 4096 {np.mean([acc(x, "raw 4096") for x in sub]):.3f}'
    for c in conds:
        if ': memory + raw' in c: line += f' | {c.split(":")[0][:28]} {np.mean([acc(x, c) for x in sub]):.3f}'
    print(line)
with open('results/lvm_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=['condition', 'accuracy', 'n', 'diff']); w.writeheader(); w.writerows(rows)
