"""Convert v1 raw_<conv>.jsonl (written at end, no token counts) into the v2 per-session cache so that
re-running extract.py reuses the exact v1 generations (no new GPU decoding) and applies salvage to
truncated sessions. Truncation flags come from meta_<conv>.json. Moves old facts/meta aside."""
import json, os, sys
F = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/results/pilot_locomo/facts"
for cid in sys.argv[1:]:
    meta = json.load(open(f"{F}/meta_{cid}.json")); tr = set(meta["truncated"])
    rows = [json.loads(l) for l in open(f"{F}/raw_{cid}.jsonl")]
    os.rename(f"{F}/raw_{cid}.jsonl", f"{F}/v1_raw_{cid}.jsonl")
    for x in ("facts", "meta"):
        os.rename(f"{F}/{x}_{cid}." + ("jsonl" if x == "facts" else "json"), f"{F}/v1_{x}_{cid}." + ("jsonl" if x == "facts" else "json"))
    with open(f"{F}/raw_{cid}.jsonl", "w") as f:
        for r in rows:
            if "raw" in r and "nin" not in r:  # v1 final dump (repair outputs are not stored separately)
                f.write(json.dumps({"session": r["session"], "raw": r["raw"], "nin": 0, "nout": 0,
                                    "trunc": r["session"] in tr}) + "\n")
    print(cid, len(rows), "truncated", sorted(tr))
