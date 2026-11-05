import json, glob, random, csv
L = "ABCDE"; D = ["240", "480"]
R = {}
for f in glob.glob("results/tsel/*.jsonl"):
    for l in open(f):
        x = json.loads(l); R[x["qid"]] = x
B = {}
for f in glob.glob("results/base/*.jsonl"):
    for l in open(f):
        x = json.loads(l); B[x["qid"]] = x
def ok(lp, a): return float(max(range(5), key=lambda i: lp[i]) == L.index(a))
qids = sorted(R); filt = [q for q in qids if q in B and ok(B[q]["res"]["text_only"], B[q]["answer"]) == 0 and ok(B[q]["res"]["evidence_only"], B[q]["answer"]) == 1]
RULES = ['random', 'uniform', 'novelty', 'later use', 'coverage', 'question-aware upper bound']; FR = [5, 10, 25]
conds = ['none', 'all', 'full'] + [f'{r} {f}%' for f in FR for r in RULES]
random.seed(0)
def vals(QS, c):
    return {q: [ok(R[q]['res'][d][c], R[q]['answer']) for d in D if d in R[q]['res'] and c in R[q]['res'][d]] for q in QS}
def acc(QS, c):
    v = [x for xs in vals(QS, c).values() for x in xs]; return sum(v) / len(v), len(v)
def diff(QS, a, b):
    va, vb = vals(QS, a), vals(QS, b); per = {q: [x - y for x, y in zip(va[q], vb[q])] for q in QS if va[q] and len(va[q]) == len(vb[q])}
    ks = list(per); m = lambda s: sum(sum(per[q]) for q in s) / sum(len(per[q]) for q in s)
    bs = sorted(m(random.choices(ks, k=len(ks))) for _ in range(2000)); return "%+.3f [%+.3f, %+.3f]" % (m(ks), bs[50], bs[1949])
def recall(c):
    v = [R[q]['res'][d][c + ' attention recall'] for q in qids for d in D if d in R[q]['res'] and c + ' attention recall' in R[q]['res'][d]]; return sum(v) / len(v)
rows = []
print('questions', len(qids), 'memory-dependent subset', len(filt))
for sub, QS in [('all', qids), ('memory-dependent', filt)]:
    print('==', sub)
    for c in ['none', 'all', 'full']:
        a, n = acc(QS, c); print('  %-40s %.3f (n=%d)' % (c, a, n)); rows.append(dict(subset=sub, condition=c, accuracy=round(a, 3), n=n))
    for f in FR:
        for r in RULES:
            c = f'{r} {f}%'; a, n = acc(QS, c); rc = recall(c)
            dv = diff(QS, c, f'random {f}%') if r != 'random' else ''
            print('  %-40s %.3f  attention recall %.3f  minus random %s' % (c, a, rc, dv)); rows.append(dict(subset=sub, condition=c, accuracy=round(a, 3), n=n, attention_recall=round(rc, 3), minus_random=dv))
w = csv.DictWriter(open('results/tsel_summary.csv', 'w'), fieldnames=['subset', 'condition', 'accuracy', 'n', 'attention_recall', 'minus_random']); w.writeheader(); w.writerows(rows)
