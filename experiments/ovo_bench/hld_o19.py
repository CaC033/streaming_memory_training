
import json, glob, collections
R = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
Q = {json.loads(l)["id"]: json.loads(l) for l in open(R + "data/ovo_mcq_rtbt.jsonl")}
P = collections.defaultdict(dict)
for f in glob.glob(R + "results/ovo_s19/kf_p*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r.get("kind") == "q" and r["task"] == "HLD": P[r["reading"]][r["id"]] = r["pred"]
ids = sorted(P["main"]); print("HLD", len(ids))
gtt = collections.Counter(Q[i]["options"][Q[i]["gt"]] for i in ids); print("gt option text top", gtt.most_common(4))
for k in ["main", "rec_m", "other_m"]:
    c = collections.Counter(Q[i]["options"][P[k][i]] for i in ids); print(k, "pred option text top", c.most_common(4))
x = ids[0]; print("example:", Q[x]["question"][:200], Q[x]["options"], "gt", Q[x]["gt"])

