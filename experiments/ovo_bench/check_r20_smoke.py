
import json, glob, collections
B = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/"
for nm, ref in [("lvb", "lvb_s18/kf_p*.jsonl"), ("ovo", "ovo_s19/kf_p*.jsonl")]:
    q = [json.loads(l) for l in open(B + "r20_smoke/%s.jsonl" % nm)]; q = [r for r in q if r.get("kind") == "q"]
    R = {}
    for f in glob.glob(B + ref):
        for l in open(f):
            r = json.loads(l)
            if r.get("kind") == "q" and r["reading"] == "rec_m": R[r["id"]] = r
    m = [r for r in q if r["reading"] == "rec_m"]
    print(nm, dict(collections.Counter(r["reading"] for r in q)), "rec_m n_text equal to earlier run", sum(r["n_text"] == R[r["id"]]["n_text"] for r in m if r["id"] in R), "/", len(m),
          "cut", sum(r["rec_cut"] for r in m), "dropped old vs low", [(r["n_dropped"]) for r in q if r["reading"] in ("old_m",)][:3])

