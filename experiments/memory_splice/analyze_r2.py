
import json, glob, random, csv
L = "ABCDE"; D = ["0", "30", "60", "120", "240", "480"]; W = 4096
def load(d):
    R = {}
    for f in glob.glob(f"results/{d}/*.jsonl"):
        for l in open(f):
            x = json.loads(l); R[x["qid"]] = x
    return R
TAGS = ["r_learned_real", "r_learned_blackev", "r_cosine_real", "r_single_real", "r_fifo_real"]
M = {k: load(k) for k in TAGS}
qids = sorted(set.intersection(*[set(v) for v in M.values()]))
print("questions", len(qids), {k: len(v) for k, v in M.items()})
def ok(lp, a): return float(max(range(5), key=lambda i: lp[i]) == L.index(a))
def fully_old(q, d):
    a = M["r_learned_real"][q]["res"].get(d, {}).get(f"win{W}_reset"); b = M["r_learned_blackev"][q]["res"].get(d, {}).get(f"win{W}_reset")
    return a is not None and b is not None and max(abs(x - y) for x, y in zip(a, b)) < 0.05
def fully(q, d): return d in ("120", "240", "480")
NAMES = {"r_learned_real": "learned routing", "r_cosine_real": "fixed cosine threshold", "r_single_real": "single item", "r_fifo_real": "keep last 4 segments, no merging", "r_learned_blackev": "learned routing, evidence blacked"}
def cell(q, d, tag, key):
    r = M[tag][q]["res"].get(d, {}); return None if key not in r else ok(r[key], M[tag][q]["answer"])
COND = [(f"{NAMES[t]}: memory", t, f"win{W}_mem") for t in TAGS] + [("no memory branch (window + native state)", "r_learned_real", f"win{W}_memclear"),
        ("window only, state cleared", "r_learned_real", f"win{W}_reset"), ("full KV", "r_learned_real", "full")]
CD = {c[0]: c[1:] for c in COND}
random.seed(0)
def acc(c, ds=None):
    t, k = CD[c]; v = [cell(q, d, t, k) for q in qids for d in (ds or D) if fully(q, d)]; v = [x for x in v if x is not None]
    return (sum(v) / len(v) if v else float("nan")), len(v)
def diff(a, b):
    ta, ka = CD[a]; tb, kb = CD[b]; per = {}
    for q in qids:
        xs = [cell(q, d, ta, ka) - cell(q, d, tb, kb) for d in D if fully(q, d) and cell(q, d, ta, ka) is not None and cell(q, d, tb, kb) is not None]
        if xs: per[q] = xs
    ks = list(per); m = lambda s: sum(sum(per[q]) for q in s) / sum(len(per[q]) for q in s)
    bs = sorted(m(random.choices(ks, k=len(ks))) for _ in range(2000))
    return "%+.3f [%+.3f, %+.3f]" % (m(ks), bs[50], bs[1949])
rows = []
print("== fully evicted positions (question >= 120 s after evidence, window ~80 s)")
for c, _, _ in COND:
    a, n = acc(c); far, nf = acc(c, ["240", "480"]); print("  %-55s %.3f (n=%d)  | d>=240: %.3f (n=%d)" % (c, a, n, far, nf)); rows.append(dict(condition=c, accuracy=round(a, 3), n=n, acc_d240_480=round(far, 3), n_far=nf))
base = "no memory branch (window + native state)"
for t in ["r_learned_real", "r_cosine_real", "r_single_real", "r_fifo_real"]:
    s = diff(f"{NAMES[t]}: memory", base); print("  %-45s minus no memory: %s" % (NAMES[t], s)); rows.append(dict(condition=f"{NAMES[t]} minus no memory", accuracy=s))
for a, b in [("r_learned_real", "r_cosine_real"), ("r_learned_real", "r_fifo_real"), ("r_learned_real", "r_single_real"), ("r_cosine_real", "r_fifo_real"), ("r_learned_real", "r_learned_blackev")]:
    s = diff(f"{NAMES[a]}: memory", f"{NAMES[b]}: memory"); print("  %-30s minus %-35s %s" % (NAMES[a], NAMES[b], s)); rows.append(dict(condition=f"{NAMES[a]} minus {NAMES[b]}", accuracy=s))
print("== by distance (all positions)")
for c, _, _ in COND:
    t, k = CD[c]; vals = []
    for d in D:
        v = [cell(q, d, t, k) for q in qids]; v = [x for x in v if x is not None]; vals.append("%.3f" % (sum(v) / len(v)))
    print("  %-55s %s" % (c, " ".join(vals)))
for t in ["r_learned_real", "r_cosine_real", "r_single_real", "r_fifo_real"]:
    ws = [M[t][q]["writes"] for q in qids]; print("  writes %-35s" % NAMES[t], {k: round(sum(x.get(k, 0) for x in ws) / len(ws), 1) for k in ["merge", "new", "replace", "skip"]})
w = csv.DictWriter(open("results/routing_compare_dist.csv", "w"), fieldnames=["condition", "accuracy", "n", "acc_d240_480", "n_far"]); w.writeheader(); w.writerows(rows)
