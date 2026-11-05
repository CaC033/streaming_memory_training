
import json, csv, collections
E = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/"
Q = [json.loads(l) for l in open(E + "ovo_bench/data/ovo_mcq_rtbt.jsonl")]
print("questions", len(Q), "videos", len({x["video_rel"] for x in Q}), "keys", sorted(Q[0].keys())[:20])
ct = collections.Counter(x["task"] for x in Q); print(dict(ct))
rt = collections.defaultdict(list)
for x in Q: rt[x["task"]].append(float(x["realtime"]))
import numpy as np
print({t: (int(np.median(v)), int(np.percentile(v, 90))) for t, v in rt.items()})
print("realtime > 90 s by task", {t: sum(r > 90 for r in v) for t, v in rt.items()})
for r in csv.DictReader(open(E + "ledger.csv")):
    if r["id"] in ("ovo-01", "ovo-02"): print(r["id"], "gpu_hours", r["gpu_hours"], "|", r["notes"][:200])

