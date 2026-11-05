import json, glob, numpy as np, collections
rng = np.random.default_rng(0); L = 'ABCD'
E = {}
for f in glob.glob('results/lvb_evonly/p*.jsonl'):
    for l in open(f): r = json.loads(l); E[r['uid']] = r
S = {}
for f in glob.glob('results/lvb_store/*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'q': S[r['uid']] = r
U = [u for u in E if u in S]; print('questions', len(U), 'videos', len({E[u]['video'] for u in U}))
def ok(r, c): return float(int(np.argmax(r['res'][c])) == L.index(r['answer']))
rows = []
for u in U:
    e, s = E[u], S[u]; d = dict(uid=u, video=e['video'], span=e['b'] - e['a'], qtype=e['qtype'], count='how many' in json.dumps(e).lower())
    d['question only'] = ok(e, 'question only'); d['evidence 1 fps'] = ok(e, 'evidence only, 1 fps, 320x240')
    d['evidence 2 fps 448'] = ok(e, 'evidence only, 2 fps, 448x336') if 'evidence only, 2 fps, 448x336' in e['res'] else None
    d['full KV'] = ok(s, 'full KV'); d['window only'] = ok(s, 'window only'); d['store 5%'] = ok(s, 'stored later-use 5%'); rows.append(d)
def vboot(sel, a, b):
    by = collections.defaultdict(list)
    for d in sel:
        if d[a] is not None and d[b] is not None: by[d['video']].append(d[a] - d[b])
    ks = list(by); tot = np.array([sum(by[k]) for k in ks]); cnt = np.array([len(by[k]) for k in ks]); bs = []
    for _ in range(2000): i = rng.integers(0, len(ks), len(ks)); bs.append(tot[i].sum() / cnt[i].sum())
    return f'{tot.sum() / cnt.sum():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
C = ['question only', 'window only', 'store 5%', 'full KV', 'evidence 1 fps', 'evidence 2 fps 448']
def line(sel, nm):
    print(f'{nm:42s} n {len(sel):5d} | ' + ' '.join(f"{c} {np.mean([d[c] for d in sel if d[c] is not None]):.3f}" if any(d[c] is not None for d in sel) else f'{c} -' for c in C))
line(rows, 'all')
print('evidence 1 fps minus full KV (video bootstrap):', vboot(rows, 'evidence 1 fps', 'full KV'))
fw = [d for d in rows if d['full KV'] == 0]; fr = [d for d in rows if d['full KV'] == 1]
print('full-KV errors %d: fixed by evidence-only %.3f | full-KV correct %d: broken by evidence-only %.3f' % (len(fw), np.mean([d['evidence 1 fps'] for d in fw]), len(fr), 1 - np.mean([d['evidence 1 fps'] for d in fr])))
print('== by evidence span')
for lo, hi in [(0, 30), (30, 120), (120, 600), (600, 1e9)]:
    sel = [d for d in rows if lo <= d['span'] < hi]; line(sel, f'span {lo}-{hi if hi < 1e9 else "inf"} s')
    print(f'      evidence 1 fps minus full: {vboot(sel, "evidence 1 fps", "full KV")}')
print('== by question type')
for t in sorted({t for d in rows for t in d['qtype']}):
    sel = [d for d in rows if t in d['qtype']]; line(sel, t); print(f'      evidence 1 fps minus full: {vboot(sel, "evidence 1 fps", "full KV")}')
sel = [d for d in rows if d['count']]; line(sel, 'counting (how many)')
print('== perception probe (span <= 120 s): 2 fps 448 minus 1 fps 320 evidence-only:', vboot([d for d in rows if d['evidence 2 fps 448'] is not None], 'evidence 2 fps 448', 'evidence 1 fps'))
print('== where full-KV errors come from (each error assigned to the first matching class)')
cls = collections.Counter()
for d in fw:
    if d['evidence 1 fps'] == 1: c = 'evidence-only right: locating / distraction'
    elif d['span'] > 600: c = 'evidence-only wrong, span > 10 min: integration over long spans'
    elif d['evidence 2 fps 448'] == 1: c = 'evidence-only wrong at 1 fps, right at 2 fps 448: perception'
    else: c = 'evidence-only wrong, short span, not fixed by resolution: perception or reasoning'
    cls[c] += 1
for c, n in cls.most_common(): print(f'   {c:75s} {n:4d} ({n / len(fw):.2f})')
print('   of those errors, answerable from the question alone: %.3f' % np.mean([d['question only'] for d in fw]))
json.dump(rows, open('results/lvb_evonly_rows.json', 'w'))
