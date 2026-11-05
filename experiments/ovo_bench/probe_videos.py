import json, os, sys, cv2, collections
from concurrent.futures import ProcessPoolExecutor
D = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data"
ann = json.load(open(f"{D}/ovo_bench_new.json"))
def qtimes(x):
    if "realtime" in x: return [float(x["realtime"])]
    return [float(t["realtime"]) for t in x.get("test_info", [])]
need = collections.defaultdict(float)
for x in ann:
    for t in qtimes(x): need[x["video"]] = max(need[x["video"]], t)
def root():
    for c in [D, f"{D}/src_videos"]:
        if os.path.exists(os.path.join(c, ann[0]["video"])): return c
    return None
R = root()
def probe(v):
    p = os.path.join(R, v) if R else v
    out = {"video": v, "exists": os.path.exists(p), "max_query": need[v]}
    if not out["exists"]: return out
    cap = cv2.VideoCapture(p)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0; n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    out.update(fps=fps, frames=n, w=int(cap.get(3)), h=int(cap.get(4)), dur=(n / fps if fps else None), bytes=os.path.getsize(p))
    ok0, _ = cap.read()
    t = max(0.0, min(need[v], out["dur"] or 0) - 0.5)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); okq, _ = cap.read()
    out.update(read_first=bool(ok0), read_at_query=bool(okq)); cap.release(); return out
if __name__ == "__main__":
    print("root", R, flush=True)
    vids = sorted(need)
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as ex:
        res = list(ex.map(probe, vids, chunksize=4))
    json.dump(res, open(f"{D}/../video_probe.json", "w"))
    bad = [r for r in res if not (r["exists"] and r.get("read_first") and r.get("read_at_query"))]
    print("videos", len(res), "bad", len(bad)); [print(b) for b in bad[:20]]
