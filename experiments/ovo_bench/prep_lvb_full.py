import json, re, cv2, glob, collections, pandas as pd
B = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments"; D = f"{B}/lvu_oracle_ecbench/data"
df = pd.read_parquet(glob.glob(f"{D}/lvbench_meta/data/*.parquet")[0])
def ts(s):
    q = [int(x) for x in s.strip().split(':')]; return q[0]*3600+q[1]*60+q[2] if len(q) == 3 else q[0]*60+q[1]
meta = {}
for v in sorted(df.key.unique()):
    cap = cv2.VideoCapture(f"{D}/videos_raw/{v}.mp4"); fps = cap.get(cv2.CAP_PROP_FPS); n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    assert fps and n, v
    meta[v] = dict(w=int(cap.get(3)), h=int(cap.get(4)), fps=fps, dur=n / fps); cap.release()
old = {json.loads(l)["id"] for l in open(f"{B}/ovo_bench/data/lvb_mcq76_stream.jsonl")}
out = []; noev = 0
for _, q in df.iterrows():
    parts = re.split(r"\n\(([A-D])\) ", q.question); stem = parts[0]; opts = parts[2::2]; letters = parts[1::2]
    assert letters == list("ABCD"[:len(letters)]) and len(opts) >= 2, q.uid
    try: a, b = [ts(x) for x in q.time_reference.split('-')]
    except Exception: a = b = None; noev += 1
    m = meta[q.key]
    out.append(dict(id=int(q.uid), task=list(q.question_type)[0], track="lvbench", video=f"{D}/videos_raw/{q.key}.mp4", video_rel=q.key, realtime=m["dur"],
                    duration=m["dur"], fps=m["fps"], w=m["w"], h=m["h"], question=stem, options=opts, gt="ABCD".index(q.answer), gt_letter=q.answer, ev_a=a, ev_b=b,
                    in76=int(q.uid) in old))
with open(f"{B}/ovo_bench/data/lvb_full_stream.jsonl", "w") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
new_on_old = {o["video_rel"] for o in out if not o["in76"] and any(p["video_rel"] == o["video_rel"] and p["in76"] for p in out)}
print(len(out), "videos", len(meta), "no evidence time", noev, "new questions", sum(not o["in76"] for o in out),
      "old videos gaining questions", len(new_on_old), "video hours", round(sum(m["dur"] for m in meta.values()) / 3600, 1))
