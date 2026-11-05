import json, glob, random, csv
L = "ABCDE"; D = ["240", "480"]
R = {}
for f in glob.glob("results/gist/*.jsonl"):
    for l in open(f):
        x = json.loads(l); R[x["qid"]] = x
B = {}
for f in glob.glob("results/base/*.jsonl"):
    for l in open(f):
        x = json.loads(l); B[x["qid"]] = x
def ok(lp, a): return float(max(range(5), key=lambda i: lp[i]) == L.index(a))
qids = sorted(R); filt = [q for q in qids if q in B and ok(B[q]["res"]["text_only"], B[q]["answer"]) == 0 and ok(B[q]["res"]["evidence_only"], B[q]["answer"]) == 1]
C = ['none', 'evidence summary tokens', 'evidence random visual, same count', 'evidence random visual 5%', 'all evidence tokens',
     'all evicted summary tokens', 'all evicted random visual, same count', 'all evicted later-use visual, same count', 'full']
random.seed(0)
def vals(QS, c): return {q: [ok(R[q]['res'][d][c], R[q]['answer']) for d in D if d in R[q]['res'] and c in R[q]['res'][d]] for q in QS}
def acc(QS, c):
    v = [x for xs in vals(QS, c).values() for x in xs]; return sum(v) / len(v), len(v)
def diff(QS, a, b):
    va, vb = vals(QS, a), vals(QS, b); per = {q: [x - y for x, y in zip(va[q], vb[q])] for q in QS if va[q] and len(va[q]) == len(vb[q])}
    ks = list(per); m = lambda s: sum(sum(per[q]) for q in s) / sum(len(per[q]) for q in s)
    bs = sorted(m(random.choices(ks, k=len(ks))) for _ in range(2000)); return "%+.3f [%+.3f, %+.3f]" % (m(ks), bs[50], bs[1949])
cnt = [R[q]['res'][d]['counts'] for q in qids for d in D if d in R[q]['res'] and 'counts' in R[q]['res'][d]]
print('questions', len(qids), 'subset', len(filt), 'mean counts', {k: round(sum(c[k] for c in cnt) / len(cnt), 1) for k in cnt[0]})
rows = []
for sub, QS in [('all', qids), ('memory-dependent', filt)]:
    print('==', sub)
    for c in C:
        a, n = acc(QS, c); print('  %-45s %.3f (n=%d)' % (c, a, n)); rows.append(dict(subset=sub, condition=c, accuracy=round(a, 3), n=n))
    for a_, b_ in [('evidence summary tokens', 'evidence random visual, same count'), ('evidence summary tokens', 'none'),
                   ('all evicted summary tokens', 'all evicted random visual, same count'), ('all evicted summary tokens', 'all evicted later-use visual, same count'),
                   ('all evicted summary tokens', 'none'), ('all evicted later-use visual, same count', 'all evicted random visual, same count'), ('all evicted random visual, same count', 'none')]:
        s = diff(QS, a_, b_); print('  %-42s minus %-42s %s' % (a_, b_, s)); rows.append(dict(subset=sub, condition=f'{a_} minus {b_}', accuracy=s))
w = csv.DictWriter(open('results/gist_summary.csv', 'w'), fieldnames=['subset', 'condition', 'accuracy', 'n']); w.writeheader(); w.writerows(rows)
