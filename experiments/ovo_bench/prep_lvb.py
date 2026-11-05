import json, re, cv2, collections
B = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments"
D = f"{B}/lvu_oracle_ecbench/data"
Q = [json.loads(l) for l in open(f"{D}/lvb_mcq76.jsonl")]
meta = {}
for v in sorted(set(q["video"] for q in Q)):
    cap = cv2.VideoCapture(f"{D}/videos_raw/{v}.mp4"); fps = cap.get(cv2.CAP_PROP_FPS); n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    meta[v] = dict(w=int(cap.get(3)), h=int(cap.get(4)), fps=fps, dur=n / fps if fps else None); cap.release()
out = []; bad = 0
for q in Q:
    parts = re.split(r"\n\(([A-D])\) ", q["question"])
    stem = parts[0]; opts = parts[2::2]; letters = parts[1::2]
    if letters != list("ABCD"[:len(letters)]) or len(opts) < 2: bad += 1; continue
    m = meta[q["video"]]; dur = min(float(q["duration"]), m["dur"] or 1e9)
    out.append(dict(id=int(q["uid"]), task=q["qtype"][0], track="lvbench", video=f"{D}/videos_raw/{q['video']}.mp4", video_rel=q["video"], realtime=dur,
                    duration=dur, fps=m["fps"], w=m["w"], h=m["h"], question=stem, options=opts, gt="ABCD".index(q["answer"]), gt_letter=q["answer"], ev_a=q["a"], ev_b=q["b"]))
with open(f"{B}/ovo_bench/data/lvb_mcq76_stream.jsonl", "w") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
print(len(out), "bad", bad, "res", collections.Counter((m["w"], m["h"]) for m in meta.values()).most_common(5),
      "dur h", round(sum(m["dur"] for m in meta.values()) / 3600, 1), "ids unique", len(set(o["id"] for o in out)))
