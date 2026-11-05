
import json, glob, numpy as np
B = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/"
q = [json.loads(l) for l in open(B + "lvb_s18_smoke/s18.jsonl")]; q = [r for r in q if r.get("kind") == "q"]
nw = {}
for l in open(B + "lvb_s18_smoke/nowrite.jsonl"):
    r = json.loads(l)
    if r.get("kind") == "q": nw[r["id"]] = r
mn = [r for r in q if r["reading"] == "main"]
same = sum(r["logits"] == nw[r["id"]]["logits"] and r["store_fp"] == nw[r["id"]]["store_fp"] for r in mn)
print("MAIN_IDENTICAL %d/%d" % (same, len(mn)))
from collections import Counter; print("readings", dict(Counter(r["reading"] for r in q)))
tot = 0
for f in glob.glob(B + "lvb_s18_smoke/rec/*.json"):
    R = json.load(open(f)); vs = R["video_s"]; tot += R["total_s"] / vs
    print(R["video"], "events", R["n_events"], "pairs/event %.1f" % (R["n_pairs"] / R["n_events"]), "vtok/event %.0f" % (R["write_video_tok"] / R["n_events"]),
          "write %.3f merge %.3f merge_sem %.3f decode %.3f total %.3f" % (R["write_s"] / vs, R["merge_s"] / vs, R["merge_sem_s"] / vs, R["decode_s"] / vs, R["total_s"] / vs),
          "tok A %d B %d" % (R["record_tok"], R["record_sem_tok"]), "merges A %d B %d" % (R["n_merge"], R["n_merge_sem"]), "levels B", Counter(R["levels_sem"]), "hit", R["write_hit_limit"])
print("COST_MEAN %.3f" % (tot / 2))

