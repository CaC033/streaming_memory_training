import json, glob, random, csv
from collections import defaultdict
L = "ABCD"; Q = []; V = []
for f in glob.glob("results/lvb_store/*.jsonl"):
    for l in open(f):
        x = json.loads(l); (Q if x.get('kind') == 'q' else V).append(x)
def ok(lp, a): return float(max(range(4), key=lambda i: lp[i]) == L.index(a))
C = ['window only', 'stored later-use 1%', 'stored later-use 2%', 'stored later-use 5%', 'stored random 5%', 'full KV']
random.seed(0)
def acc(rows, c):
    v = [ok(r['res'][c], r['answer']) for r in rows if c in r['res']]; return (sum(v) / len(v) if v else float('nan')), len(v)
def diff(rows, a, b):
    rs = [r for r in rows if a in r['res'] and b in r['res']]; d = [ok(r['res'][a], r['answer']) - ok(r['res'][b], r['answer']) for r in rs]
    bs = sorted(sum(random.choices(d, k=len(d))) / len(d) for _ in range(2000)); return "%+.3f [%+.3f, %+.3f]" % (sum(d) / len(d), bs[50], bs[1949])
print('questions', len(Q), 'videos', len(V), 'mean stored tokens', {k: round(sum(r['n_mem'][k] for r in Q) / len(Q)) for k in Q[0]['n_mem']}, 'mean full tokens', round(sum(r['n_full'] for r in Q) / len(Q)))
def dist_bin(r):
    d = r['duration'] - r['b']
    return '1. evidence in last 80 s (in window)' if d < 80 else '2. 80 s - 10 min before end' if d < 600 else '3. 10 - 30 min before end' if d < 1800 else '4. > 30 min before end'
rows = []
groups = [('all', Q)] + sorted([(k, [r for r in Q if dist_bin(r) == k]) for k in set(map(dist_bin, Q))])
qt = defaultdict(list)
for r in Q:
    for t in r['qtype']: qt[t].append(r)
groups += sorted([('type: ' + k, v) for k, v in qt.items()])
for name, rs in groups:
    line = '  %-42s n=%4d ' % (name, len(rs)) + ' '.join('%s %.3f' % (c.replace('stored ', ''), acc(rs, c)[0]) for c in C)
    print(line); rows.append(dict(group=name, n=len(rs), **{c: round(acc(rs, c)[0], 3) for c in C}))
print('== paired differences (all questions)')
for a, b in [('stored later-use 5%', 'window only'), ('stored later-use 5%', 'stored random 5%'), ('stored later-use 2%', 'window only'), ('stored later-use 1%', 'window only'), ('full KV', 'window only'), ('full KV', 'stored later-use 5%')]:
    print('  %-22s minus %-22s %s' % (a, b, diff(Q, a, b)))
far = [r for r in Q if r['duration'] - r['b'] >= 600]
print('== paired differences, evidence >= 10 min before end (n=%d)' % len(far))
for a, b in [('stored later-use 5%', 'window only'), ('stored later-use 5%', 'stored random 5%'), ('full KV', 'window only'), ('full KV', 'stored later-use 5%')]:
    print('  %-22s minus %-22s %s' % (a, b, diff(far, a, b)))
w = csv.DictWriter(open('results/lvb_store_summary.csv', 'w'), fieldnames=['group', 'n'] + C); w.writeheader(); w.writerows(rows)
