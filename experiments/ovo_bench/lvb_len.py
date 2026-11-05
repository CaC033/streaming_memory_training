
import json, collections
Q = [json.loads(l) for l in open("data/lvb_full_stream.jsonl")]
need = {}
for x in Q: need[x["video_rel"]] = max(need.get(x["video_rel"], 0), float(x["realtime"]))
L = sorted(need.values()); n84 = [v for v in need if need[v] > 5041]
print("videos", len(L), "median %.0f s" % L[len(L)//2], "max %.0f" % L[-1], "total h %.1f" % (sum(L)/3600))
print("videos > 84 min", len(n84), "questions in them", sum(x["video_rel"] in n84 for x in Q))

