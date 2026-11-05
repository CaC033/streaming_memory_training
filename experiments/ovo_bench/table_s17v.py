
import json, glob, collections, random
R = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
L = collections.defaultdict(dict); task = {}; vid = {}
for f in sorted(glob.glob(R + "results/lvb_s17/kf4_p*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if r.get("kind") != "q": continue
        L[r["reading"]][r["id"]] = r["correct"]; task[r["id"]] = r["task"]; vid[r["id"]] = r["video"]
ids = sorted(L["main"]); oth = sorted(set(L["other_m"]))
AGG = {"event understanding", "temporal grounding", "summarization"}
T = [("event understanding", "事件理解"), ("temporal grounding", "时间定位"), ("summarization", "总结"), ("entity recognition", "实体识别"), ("key information retrieval", "关键信息"), ("reasoning", "推理")]
G = [("全部", lambda t: True), ("聚合类", lambda t: t in AGG), ("细节类", lambda t: t not in AGG)] + [(z, (lambda e: (lambda t: t == e))(e)) for e, z in T]
def boot(a, sub, B=2000):
    byv = collections.defaultdict(list)
    for i in sub: byv[vid[i]].append(L[a][i] - L["main"][i])
    vs = sorted(byv); rng = random.Random(0); out = []
    for _ in range(B):
        s = [byv[rng.choice(vs)] for _ in vs]; out.append(100 * sum(sum(x) for x in s) / sum(len(x) for x in s))
    out.sort(); return out[50], out[1949]
def cell(k, sub):
    a = 100 * sum(L[k][i] for i in sub) / len(sub)
    if k == "main": return "%.1f" % a
    return "%.1f (%+.1f)" % (a, a - 100 * sum(L["main"][i] for i in sub) / len(sub))
def table(title, base, rows):
    subs = [[i for i in base if fn(task[i])] for _, fn in G]
    print(title); print("| 读法 | " + " | ".join("%s (%d)" % (g, len(s)) for (g, _), s in zip(G, subs)) + " |"); print("|---" * (len(G) + 1) + "|")
    for k, nm in rows: print("| %s | " % nm + " | ".join(cell(k, s) for s in subs) + " |")
    print("\n区间（相对只读视觉的差，按视频重采样 95%）")
    print("| 读法 | 全部 | 聚合类 | 细节类 |"); print("|---|---|---|---|")
    for k, nm in rows:
        if k == "main": continue
        print("| %s | " % nm + " | ".join("[%+.1f, %+.1f]" % boot(k, s) for s in subs[:3]) + " |")
    print()
A = [("main", "只读视觉（细节库 A）"), ("rec", "+ 自己的记录，多读 2K"), ("rec_m", "+ 自己的记录，同预算"), ("hr_m", "+ 离线高清记录，同预算（参照）")]
B = [("main", "只读视觉（细节库 A）"), ("rec", "+ 自己的记录，多读 2K"), ("other", "+ 别的视频记录，多读 2K"), ("rec_m", "+ 自己的记录，同预算"), ("other_m", "+ 别的视频记录，同预算"), ("hr_m", "+ 离线高清记录，同预算（参照）")]
table("## 表 1：全部 1,549 题 / 103 个视频。准确率 %，括号内为相对只读视觉的差（列名后括号是题数）", ids, A)
table("## 表 2：内容对照，1,387 题 / 91 个视频（每份第一个视频没有别的视频记录）", oth, B)

