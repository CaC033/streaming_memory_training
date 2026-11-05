
import json, glob, sys, numpy as np
B = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/"
sm = [json.loads(l) for l in open(B + "lvb_s17_smoke/s17.jsonl")]
q = [r for r in sm if r.get("kind") == "q"]; vids = sorted({r["video"] for r in q})
ref = {}
nw = {}
for l in open(B + "lvb_s17_smoke/nowrite.jsonl"):
    r = json.loads(l)
    if r.get("kind") == "q": nw[r["id"]] = r
for f in glob.glob(B + "lvb_kf15/kf_p*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r.get("kind") == "q" and r["video"] in vids and r["reading"] == "main": ref[r["id"]] = r
mn = [r for r in q if r["reading"] == "main"]
print("WRITE vs NOWRITE: rows", len(mn), "logits identical", sum(r["logits"] == nw[r["id"]]["logits"] for r in mn), "store_fp identical", sum(r["store_fp"] == nw[r["id"]]["store_fp"] for r in mn))
d = [max(abs(a - b) for a, b in zip(r["logits"], ref[r["id"]]["logits"])) for r in mn if r["id"] in ref]
print("main rows", len(mn), "matched", len(d), "max logit diff", max(d) if d else None, "pred same", sum(r["pred"] == ref[r["id"]]["pred"] for r in mn if r["id"] in ref),
      "store_fp same", sum(r["store_fp"] == ref[r["id"]]["store_fp"] for r in mn if r["id"] in ref))
from collections import defaultdict
acc = defaultdict(list)
for r in q: acc[r["reading"]].append(r["correct"])
print({k: (len(v), round(100 * np.mean(v), 1)) for k, v in acc.items()})
for v in vids:
    R = json.load(open(B + "lvb_s17_smoke/rec/%s.json" % v)); K = json.load(open(B + "lvb_kf4/rec/%s.json" % v))
    e1 = [(a, b) for a, b, _ in R["events"]]; e2 = [(a, b) for a, b, _ in K["events"]]
    same = sum(x[2] == y[2] for x, y in zip(R["events"], K["events"]))
    print(v, "events", len(e1), len(e2), "spans equal", e1 == e2, "event texts equal", same, "record equal", R["record"] == K["multi"],
          "tok", R["record_tok"], K["record_tok"], "write/merge/decode per video s %.3f %.3f %.3f" % (R["write_s"] / R["video_s"], R["merge_s"] / R["video_s"], R["decode_s"] / R["video_s"]),
          "total_s/video_s %.3f" % (R["total_s"] / R["video_s"]), "vtok/event %.0f" % (R["write_video_tok"] / max(1, len(e1))), "gen/event %.0f" % (R["write_gen_tok"] / max(1, len(e1))))
    if not R["record"] == K["multi"]:
        for x, y in zip(R["events"], K["events"]):
            if x[2] != y[2]: print("  first diff", x[:2], "|", x[2][:150], "||", y[2][:150]); break
other = [r for r in q if r["reading"] in ("other", "other_m")]
print("other rows", len(other), {r["src_video"] for r in other})

