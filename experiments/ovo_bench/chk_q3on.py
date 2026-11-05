
import json, glob
for f in sorted(glob.glob("/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/q3on_smoke/*.jsonl")):
    R = [json.loads(l) for l in open(f)]; q = [r for r in R if r.get("kind") == "q"]; v = [r for r in R if r.get("kind") == "video"]
    print(f.split("/")[-1], "q", len(q), "acc %.1f" % (100 * sum(r["correct"] for r in q) / max(1, len(q))), "check", [(r.get("check_maxdiff"), r.get("check_pred"), r["pred"]) for r in q if "check_maxdiff" in r], v)

