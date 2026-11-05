import json, glob, random, csv
L = "ABCDE"; D = ["0", "30", "60", "120", "240", "480"]; W = 4096
def load(d):
    R = {}
    for f in glob.glob(f"results/{d}/*.jsonl"):
        for l in open(f):
            x = json.loads(l); R[x["qid"]] = x
    return R
M = {k: load(k) for k in ["c_mem_real", "c_mem_blackev", "c_black_real", "mem_real", "base", "blackmodel_real"]}
qids = sorted(set.intersection(*[set(M[k]) for k in ["c_mem_real", "c_mem_blackev", "c_black_real"]]))
print("questions", len(qids), {k: len(v) for k, v in M.items()})
def ok(lp, a): return float(max(range(5), key=lambda i: lp[i]) == L.index(a))
B = M["base"]
filt = [q for q in qids if q in B and ok(B[q]["res"]["text_only"], B[q]["answer"]) == 0 and ok(B[q]["res"]["evidence_only"], B[q]["answer"]) == 1]
def fully_old(q, d):
    a = M["c_mem_real"][q]["res"].get(d, {}).get(f"win{W}_reset"); b = M["c_mem_blackev"][q]["res"].get(d, {}).get(f"win{W}_reset")
    return a is not None and b is not None and max(abs(x - y) for x, y in zip(a, b)) < 0.05
def fully(q, d): return d in ("120", "240", "480")
COND = {"option C trained: memory": ("c_mem_real", f"win{W}_mem"), "option C trained: memory cleared at question": ("c_mem_real", f"win{W}_memclear"),
        "window only, state cleared": ("c_mem_real", f"win{W}_reset"), "full KV": ("c_mem_real", "full"),
        "option C trained, evidence blacked: memory": ("c_mem_blackev", f"win{W}_mem"),
        "option C black-trained control: memory": ("c_black_real", f"win{W}_mem"), "option C black-trained control: memory cleared": ("c_black_real", f"win{W}_memclear"),
        "option B trained: state kept": ("mem_real", f"win{W}_carry"), "untrained: state kept": ("base", f"win{W}_carry")}
def cell(q, d, c):
    m, k = COND[c]; R = M[m]
    if q not in R: return None
    r = R[q]["res"].get(d, {}); return None if k not in r else ok(r[k], R[q]["answer"])
random.seed(0)
def acc(QS, c):
    v = [cell(q, d, c) for q in QS for d in D if fully(q, d)]; v = [x for x in v if x is not None]
    return (sum(v) / len(v) if v else float("nan")), len(v)
def diff(QS, a, b):
    per = {}
    for q in QS:
        xs = [cell(q, d, a) - cell(q, d, b) for d in D if fully(q, d) and cell(q, d, a) is not None and cell(q, d, b) is not None]
        if xs: per[q] = xs
    ks = list(per); m = lambda s: sum(sum(per[q]) for q in s) / sum(len(per[q]) for q in s)
    bs = sorted(m(random.choices(ks, k=len(ks))) for _ in range(2000))
    return "%+.3f [%+.3f, %+.3f]" % (m(ks), bs[50], bs[1949])
rows = []
for sub, QS in [("all", qids), ("memory-dependent (filtered)", filt)]:
    print("==", sub, "questions", len(QS))
    for c in COND:
        a, n = acc(QS, c); print("  %-50s %.3f  (n=%d)" % (c, a, n)); rows.append(dict(subset=sub, condition=c, accuracy=round(a, 3), n_positions=n))
    for name, a, b in [("C memory minus memory cleared", "option C trained: memory", "option C trained: memory cleared at question"),
                       ("C memory: real minus blacked evidence", "option C trained: memory", "option C trained, evidence blacked: memory"),
                       ("C trained minus black-trained control", "option C trained: memory", "option C black-trained control: memory"),
                       ("C control: memory minus cleared", "option C black-trained control: memory", "option C black-trained control: memory cleared"),
                       ("C memory minus window only", "option C trained: memory", "window only, state cleared"),
                       ("C memory minus option B", "option C trained: memory", "option B trained: state kept"),
                       ("C memory minus untrained", "option C trained: memory", "untrained: state kept")]:
        s = diff(QS, a, b); print("  %-45s %s" % (name, s)); rows.append(dict(subset=sub, condition=name, accuracy=s, n_positions=""))
# distance curve (all positions incl. partial eviction)
print("== by distance (all questions)")
for c in ["option C trained: memory", "option C trained: memory cleared at question", "window only, state cleared", "full KV", "option B trained: state kept"]:
    vals = []
    for d in D:
        v = [cell(q, d, c) for q in qids]; v = [x for x in v if x is not None]; vals.append("%.3f" % (sum(v) / len(v)))
    print("  %-50s %s" % (c, " ".join(vals)))
w = csv.DictWriter(open("results/optionC_dist.csv", "w"), fieldnames=["subset", "condition", "accuracy", "n_positions"]); w.writeheader(); w.writerows(rows)
# write statistics
ws = [M["c_mem_real"][q]["writes"] for q in qids]
print("writes per question: merge %.1f new %.1f replace %.1f" % tuple(sum(x[k] for x in ws) / len(ws) for k in ["merge", "new", "replace"]))
