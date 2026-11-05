
import json, glob, collections, random
R = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
L = collections.defaultdict(dict); task = {}; vid = {}; drop = {}; RT = {}
for f in sorted(glob.glob(R + "results/ovo_s19/kf_p*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if r.get("kind") != "q": continue
        L[r["reading"]][r["id"]] = r["correct"]; task[r["id"]] = r["task"]; vid[r["id"]] = r["video"]; RT[r["id"]] = r["realtime"]
        if r["reading"] == "rec_m": drop[r["id"]] = r.get("n_dropped", 0)
for f in sorted(glob.glob(R + "results/ovo_s19/storeA_M10240_p*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if r.get("kind") == "q" and r["reading"] == "main": L["v10240"][r["id"]] = r["correct"]
print("readings", {k: len(v) for k, v in L.items()}, "videos", len(set(vid.values())))
BT = ["EPM", "HLD", "ASI"]; RTT = ["STU", "OJR", "ATR", "FPD", "ACR", "OCR"]
ZH = {"EPM": "情节记忆", "HLD": "幻觉检测", "ASI": "动作顺序", "STU": "时空理解", "OJR": "物体识别", "ATR": "属性识别", "FPD": "未来预测", "ACR": "动作识别", "OCR": "文字识别"}
ids = sorted(set(L["main"]) & set(L["rec"]) & set(L["rec_m"]) & set(L["v10240"])); oth = sorted(set(ids) & set(L["other_m"]))
def boot(a, b, sub, n=2000):
    byv = collections.defaultdict(list)
    for i in sub: byv[vid[i]].append(L[a][i] - L[b][i])
    vs = sorted(byv); rng = random.Random(0); out = []
    for _ in range(n):
        s = [byv[rng.choice(vs)] for _ in vs]; out.append(100 * sum(sum(x) for x in s) / sum(len(x) for x in s))
    out.sort(); return "%+.1f [%+.1f, %+.1f]" % (100 * sum(sum(x) for x in byv.values()) / len(sub), out[50], out[1949])
G = [("回溯类", lambda t: t in BT), ("实时类", lambda t: t in RTT)] + [(ZH[t] + " " + t, (lambda e: (lambda t: t == e))(t)) for t in BT + RTT]
def table(title, base, rows):
    subs = [[i for i in base if fn(task[i])] for _, fn in G]
    print("\n" + title); print("| 读法 | " + " | ".join("%s (%d)" % (g, len(s)) for (g, _), s in zip(G, subs)) + " |"); print("|---" * (len(G) + 1) + "|")
    for k, nm in rows:
        cells = []
        for s in subs:
            if not s: cells.append("-"); continue
            a = 100 * sum(L[k][i] for i in s) / len(s); m = 100 * sum(L["main"][i] for i in s) / len(s)
            cells.append("%.1f" % a if k == "main" else "%.1f (%+.1f)" % (a, a - m))
        print("| %s | " % nm + " | ".join(cells) + " |")
    print("\n| 读法 − 只读视觉 | 回溯类 | 实时类 |"); print("|---|---|---|")
    for k, nm in rows:
        if k != "main": print("| %s | %s | %s |" % (nm, boot(k, "main", subs[0]), boot(k, "main", subs[1])))
rows = [("main", "只读视觉（细节库 A 每层 8192）"), ("v10240", "只读视觉（细节库 A 每层 10240）"), ("rec", "+ 记录，多读 2K"), ("rec_m", "+ 记录，同预算")]
table("## 表 1：全部题（%d 题）" % len(ids), ids, rows)
full = [i for i in ids if drop.get(i, 0) > 0]
table("## 表 2：细节库已满的题（同预算时删了视觉条目，%d 题）" % len(full), full, rows)
table("## 表 3：内容对照子集（%d 题）" % len(oth), oth, [("main", "只读视觉（8192）"), ("rec", "+ 自己的记录，多读 2K"), ("other", "+ 别的视频记录，多读 2K"), ("rec_m", "+ 自己的记录，同预算"), ("other_m", "+ 别的视频记录，同预算")])
bo = [i for i in oth if task[i] in BT]
print("\n自己 − 别的视频（回溯类，%d 题）：多读 2K %s；同预算 %s" % (len(bo), boot("rec", "other", bo), boot("rec_m", "other_m", bo)))
bt = [i for i in ids if task[i] in BT]
print("多读 2K 文字 − 多 2K 视觉（10240）：回溯类 %s；实时类 %s" % (boot("rec", "v10240", bt), boot("rec", "v10240", [i for i in ids if task[i] in RTT])))
def tmean(k, sub, tasks): return sum(100 * sum(L[k][i] for i in sub if task[i] == t) / max(1, sum(task[i] == t for i in sub)) for t in tasks) / len(tasks)
print("\n按任务平均（OVO 惯例）：" + "；".join("%s 回溯 %.1f 实时 %.1f" % (k, tmean(k, ids, BT), tmean(k, ids, RTT)) for k in ["main", "v10240", "rec", "rec_m"]))
print("两种合并答案相同的比例：多读 2K %.1f%%，同预算 %.1f%%" % (100 * sum(L["sem"][i] == L["rec"][i] for i in ids) / len(ids), 100 * sum(L["sem_m"][i] == L["rec_m"][i] for i in ids) / len(ids)))
recs = [json.load(open(f)) for f in glob.glob(R + "results/ovo_s19/rec/*.json")]
vs = sum(x["video_s"] for x in recs); ne = sum(x["n_events"] for x in recs)
print("记录：%d 个视频，事件 %d，每秒视频 写 %.3f、合并 %.3f、整体 %.3f GPU 秒；触发合并的视频 %d；记录中位 %d token" % (len(recs), ne, sum(x["write_s"] for x in recs) / vs, sum(x["merge_s"] for x in recs) / vs, sum(x["total_s"] for x in recs) / vs, sum(x["n_merge"] > 0 for x in recs), sorted(x["record_tok"] for x in recs)[len(recs) // 2]))

