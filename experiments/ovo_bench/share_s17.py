
import json, glob, collections, random
R = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
L = collections.defaultdict(dict); task = {}; vid = {}
for f in sorted(glob.glob(R + "results/lvb_s17/kf4_p*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if r.get("kind") == "q": L[r["reading"]][r["id"]] = r["correct"]; task[r["id"]] = r["task"]; vid[r["id"]] = r["video"]
AGG = {"event understanding", "temporal grounding", "summarization"}
ids = sorted(L["main"]); oth = sorted(L["other_m"])
def share(a, b, sub, B=4000):
    byv = collections.defaultdict(list)
    for i in sub: byv[vid[i]].append(L[a][i] - L[b][i])
    vs = sorted(byv); rng = random.Random(1); pos = 0
    for _ in range(B):
        s = [byv[rng.choice(vs)] for _ in vs]; pos += sum(sum(x) for x in s) > 0
    return pos / B
for a, b, sub, nm in [("rec", "main", ids, "own +2K vs visual"), ("rec_m", "main", ids, "own same budget vs visual"), ("hr_m", "main", ids, "offline hr same budget vs visual")]:
    print(nm, "all %.2f agg %.2f" % (share(a, b, sub), share(a, b, [i for i in sub if task[i] in AGG])))
print("own-other same budget all %.3f" % share("rec_m", "other_m", oth))

