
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
ZH = {"entity recognition": "实体识别", "event understanding": "事件理解", "key information retrieval": "关键信息检索", "reasoning": "推理", "summarization": "总结", "temporal grounding": "时间定位"}
def boot(a, b, sub, B=2000):
    byv = collections.defaultdict(list)
    for i in sub: byv[vid[i]].append(L[a][i] - L[b][i])
    vs = sorted(byv); rng = random.Random(0); out = []
    for _ in range(B):
        s = [byv[rng.choice(vs)] for _ in vs]; out.append(100 * sum(sum(x) for x in s) / sum(len(x) for x in s))
    out.sort(); m = 100 * sum(sum(x) for x in byv.values()) / len(sub)
    return "%+.1f [%+.1f, %+.1f]" % (m, out[50], out[1949])
def acc(k, sub): return "%.1f" % (100 * sum(L[k][i] for i in sub) / len(sub))
groups = [("全部", lambda t: True), ("聚合类（事件理解+时间定位+总结）", lambda t: t in AGG), ("细节类（其余三类）", lambda t: t not in AGG)] + [(ZH[t], (lambda tt: (lambda t: t == tt))(t)) for t in sorted(ZH, key=lambda t: (t not in AGG, t))]
names = [("main", "只读视觉（细节库 A）"), ("rec", "自己的记录 +2K"), ("rec_m", "自己的记录 同预算"), ("hr_m", "离线高清记录 同预算")]
print("## 表 1：全部 1,549 题（103 个视频）准确率 %")
print("| 题组 | 题数 | " + " | ".join(n for _, n in names) + " |"); print("|---" * (len(names) + 2) + "|")
for g, fn in groups:
    s = [i for i in ids if fn(task[i])]; print("| %s | %d | " % (g, len(s)) + " | ".join(acc(k, s) for k, _ in names) + " |")
print("\n## 表 2：相对只读视觉的差（百分点，按视频重采样 95%% 区间），全部 1,549 题")
print("| 题组 | 自己的记录 +2K | 自己的记录 同预算 | 离线高清记录 同预算 |"); print("|---|---|---|---|")
for g, fn in groups:
    s = [i for i in ids if fn(task[i])]; print("| %s | " % g + " | ".join(boot(k, "main", s) for k in ["rec", "rec_m", "hr_m"]) + " |")
names2 = [("main", "只读视觉"), ("rec", "自己 +2K"), ("other", "别的视频 +2K"), ("rec_m", "自己 同预算"), ("other_m", "别的视频 同预算")]
print("\n## 表 3：内容对照，1,387 题（91 个视频；每份第一个视频没有别的视频记录）准确率 %")
print("| 题组 | 题数 | " + " | ".join(n for _, n in names2) + " |"); print("|---" * (len(names2) + 2) + "|")
for g, fn in groups:
    s = [i for i in oth if fn(task[i])]; print("| %s | %d | " % (g, len(s)) + " | ".join(acc(k, s) for k, _ in names2) + " |")
print("\n## 表 4：内容对照的差（百分点，95%% 区间），1,387 题")
print("| 题组 | 自己−别的 +2K | 自己−别的 同预算 | 别的视频 同预算 − 只读视觉 |"); print("|---|---|---|---|")
for g, fn in groups[:3]:
    s = [i for i in oth if fn(task[i])]; print("| %s | %s | %s | %s |" % (g, boot("rec", "other", s), boot("rec_m", "other_m", s), boot("other_m", "main", s)))

