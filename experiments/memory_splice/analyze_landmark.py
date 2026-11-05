import json, glob, random, csv
L = "ABCDE"; D = ["240", "480"]
R = {}
for f in glob.glob("results/landmark/*.jsonl"):
    for l in open(f):
        x = json.loads(l); R[x["qid"]] = x
B = {}
for f in glob.glob("results/base/*.jsonl"):
    for l in open(f):
        x = json.loads(l); B[x["qid"]] = x
def ok(lp, a): return float(max(range(5), key=lambda i: lp[i]) == L.index(a))
qids = sorted(R); filt = [q for q in qids if q in B and ok(B[q]["res"]["text_only"], B[q]["answer"]) == 0 and ok(B[q]["res"]["evidence_only"], B[q]["answer"]) == 1]
C = ['none', 'one stage, all stored', 'one stage, same read budget', 'two stage, landmark', 'two stage, exact scoring', 'two stage, true evidence chunks', 'two stage, landmark, all tokens of chosen chunks']
random.seed(0)
def vals(QS, c): return {q: [ok(R[q]['res'][d][c], R[q]['answer']) for d in D if d in R[q]['res'] and c in R[q]['res'][d]] for q in QS}
def acc(QS, c):
    v = [x for xs in vals(QS, c).values() for x in xs]; return sum(v) / len(v), len(v)
def diff(QS, a, b):
    va, vb = vals(QS, a), vals(QS, b); per = {q: [x - y for x, y in zip(va[q], vb[q])] for q in QS if va[q] and len(va[q]) == len(vb[q])}
    ks = list(per); m = lambda s: sum(sum(per[q]) for q in s) / sum(len(per[q]) for q in s)
    bs = sorted(m(random.choices(ks, k=len(ks))) for _ in range(2000)); return "%+.3f [%+.3f, %+.3f]" % (m(ks), bs[50], bs[1949])
cnt = [R[q]['res'][d]['counts'] for q in qids for d in D if d in R[q]['res'] and 'counts' in R[q]['res'][d]]
rec = lambda k: sum(R[q]['res'][d][k] for q in qids for d in D if d in R[q]['res'] and k in R[q]['res'][d]) / len(cnt)
print('questions', len(qids), 'subset', len(filt), 'mean counts', {k: round(sum(c[k] for c in cnt) / len(cnt), 1) for k in cnt[0]},
      'stage-1 evidence recall landmark %.3f exact %.3f' % (rec('stage1 evidence recall, landmark'), rec('stage1 evidence recall, exact')))
rows = []
for sub, QS in [('all', qids), ('memory-dependent', filt)]:
    print('==', sub)
    for c in C:
        a, n = acc(QS, c); print('  %-50s %.3f (n=%d)' % (c, a, n)); rows.append(dict(subset=sub, condition=c, accuracy=round(a, 3), n=n))
    for a_, b_ in [('two stage, landmark', 'one stage, same read budget'), ('two stage, landmark', 'one stage, all stored'), ('two stage, exact scoring', 'two stage, landmark'),
                   ('two stage, true evidence chunks', 'two stage, landmark'), ('one stage, all stored', 'none'), ('two stage, landmark, all tokens of chosen chunks', 'two stage, landmark')]:
        s = diff(QS, a_, b_); print('  %-48s minus %-36s %s' % (a_, b_, s)); rows.append(dict(subset=sub, condition=f'{a_} minus {b_}', accuracy=s))
w = csv.DictWriter(open('results/landmark_summary.csv', 'w'), fieldnames=['subset', 'condition', 'accuracy', 'n']); w.writeheader(); w.writerows(rows)
