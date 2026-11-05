
import json, glob, os, re, time, numpy as np
D = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
Q = [json.loads(l) for l in open(D + "data/lvb_full_stream.jsonl")]
need = {}
for x in Q: need[x["video_rel"]] = max(need.get(x["video_rel"], 0), int(float(x["realtime"]) + 0.5))
order = sorted(need, key=lambda v: (-need[v], v)); load = [0]*12; assign = [[] for _ in range(12)]
for v in order:
    j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
now = time.time()
for p in range(12):
    f = D + "results/lvb_s17/kf4_p%d.jsonl" % p
    done = []; secs = 0
    if os.path.exists(f):
        for l in open(f):
            r = json.loads(l)
            if r.get("kind") == "video": done.append(r["video"]); secs += r["sec_stream"]
    vs = sorted(assign[p], key=lambda v: (-need[v], v)); tot = sum(need[v] for v in vs); dv = sum(need[v] for v in done)
    logs = sorted(glob.glob(D + "logs/s17_%d_33972098.out" % p)); lg = open(logs[0]).read() if logs else ""
    gpu = re.findall(r"NVIDIA [^\n]+", lg); started = os.path.getmtime(logs[0]) if logs else None
    cur = vs[len(done)] if len(done) < len(vs) else None
    print("part %2d videos %d/%d  video-s done %6d / %6d  stream-s %6d  rate %.3f  gpu %s  current %s (%d s)" % (p, len(done), len(vs), dv, tot, secs, secs / max(1, dv), gpu, cur, need.get(cur, 0)))

