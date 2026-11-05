import json, collections
B = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench"
ann = json.load(open(f"{B}/data/ovo_bench_new.json"))
pv = {p["video"]: p for p in json.load(open(f"{B}/video_probe.json"))}
RT = ["OCR", "ACR", "ATR", "STU", "FPD", "OJR"]; BT = ["EPM", "ASI", "HLD"]
out = []; clamp = 0
for x in ann:
    if x["task"] not in RT + BT: continue
    p = pv[x["video"]]; t = float(x["realtime"])
    if t > p["dur"]: clamp += 1; t = p["dur"]
    out.append(dict(id=x["id"], task=x["task"], track="realtime" if x["task"] in RT else "backward",
                    video=f"{B}/data/src_videos/{x['video']}", video_rel=x["video"], realtime=t, realtime_orig=float(x["realtime"]),
                    duration=p["dur"], fps=p["fps"], w=p["w"], h=p["h"], question=x["question"], options=x["options"],
                    answer=x["answer"], gt=x["gt"], gt_letter="ABCDEFGH"[x["gt"]], n_options=len(x["options"])))
with open(f"{B}/data/ovo_mcq_rtbt.jsonl", "w") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
c = collections.Counter(o["task"] for o in out)
print(len(out), "clamped", clamp, dict(c), "options", dict(collections.Counter(o["n_options"] for o in out)),
      "gt letters", dict(collections.Counter(o["gt_letter"] for o in out)))
