
import json, glob
B = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/"
q = [json.loads(l) for l in open(B + "ovo_s19_smoke/s19.jsonl")]; q = [r for r in q if r.get("kind") == "q"]
nw = {}
for l in open(B + "ovo_s19_smoke/nowrite.jsonl"):
    r = json.loads(l)
    if r.get("kind") == "q": nw[r["id"]] = r
mn = [r for r in q if r["reading"] == "main"]
print("MAIN_IDENTICAL %d/%d" % (sum(r["logits"] == nw[r["id"]]["logits"] and r["store_fp"] == nw[r["id"]]["store_fp"] for r in mn), len(mn)))
from collections import Counter; print(dict(Counter(r["reading"] for r in q)))
for f in glob.glob(B + "ovo_s19_smoke/rec/*.json"):
    R = json.load(open(f)); vs = R["video_s"]
    print(R["video"][-20:], "events", R["n_events"], "pairs", R["n_pairs"], "tok", R["record_tok"], R["record_sem_tok"], "merges", R["n_merge"], R["n_merge_sem"], "total/video_s %.3f" % (R["total_s"] / vs))
print([ (r["reading"], r["n_read"], r.get("n_dropped")) for r in q if r["id"] == q[-1]["id"]])

