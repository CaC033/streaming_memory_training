
import json, glob, collections, random, sys
R = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
def load(pat):
    L = collections.defaultdict(dict); meta = {}
    for f in sorted(glob.glob(R + pat)):
        for l in open(f):
            r = json.loads(l)
            if r.get("kind") == "q": L[r["reading"]][r["id"]] = r["correct"]; meta[r["id"]] = (r["task"], r["video"])
    return L, meta
L, meta = load("results/lvb_s18/kf_p*.jsonl"); L17, _ = load("results/lvb_s17/kf4_p*.jsonl")
task = {i: m[0] for i, m in meta.items()}; vid = {i: m[1] for i, m in meta.items()}
AGG = {"event understanding", "temporal grounding", "summarization"}
T = [("event understanding", "事件理解"), ("temporal grounding", "时间定位"), ("summarization", "总结"), ("entity recognition", "实体识别"), ("key information retrieval", "关键信息"), ("reasoning", "推理")]
G = [("全部", lambda t: True), ("聚合类", lambda t: t in AGG), ("细节类", lambda t: t not in AGG)] + [(z, (lambda e: (lambda t: t == e))(e)) for e, z in T]
print("readings", {k: len(v) for k, v in L.items()}, "videos", len(set(vid.values())))
def boot(A, a, Bm, b, sub, n=2000):
    byv = collections.defaultdict(list)
    for i in sub: byv[vid[i]].append(A[a][i] - Bm[b][i])
    vs = sorted(byv); rng = random.Random(0); out = []
    for _ in range(n):
        s = [byv[rng.choice(vs)] for _ in vs]; out.append(100 * sum(sum(x) for x in s) / sum(len(x) for x in s))
    out.sort(); m = 100 * sum(sum(x) for x in byv.values()) / len(sub); return "%+.1f [%+.1f, %+.1f]" % (m, out[50], out[1949])
def table(title, base, rows):
    subs = [[i for i in base if fn(task[i])] for _, fn in G]
    print("\n" + title); print("| 读法 | " + " | ".join("%s (%d)" % (g, len(s)) for (g, _), s in zip(G, subs)) + " |"); print("|---" * (len(G) + 1) + "|")
    for k, nm in rows:
        cells = []
        for s in subs:
            a = 100 * sum(L[k][i] for i in s) / len(s); m = 100 * sum(L["main"][i] for i in s) / len(s)
            cells.append("%.1f" % a if k == "main" else "%.1f (%+.1f)" % (a, a - m))
        print("| %s | " % nm + " | ".join(cells) + " |")
    print("\n| 读法 − 只读视觉 | 全部 | 聚合类 | 细节类 |"); print("|---|---|---|---|")
    for k, nm in rows:
        if k != "main": print("| %s | " % nm + " | ".join(boot(L, k, L, "main", s) for s in subs[:3]) + " |")
ids = sorted(L["main"]); oth = sorted(L["other_m"])
A = [("main", "只读视觉（细节库 A）"), ("rec", "+ 记录（机械合并），多读 2K"), ("rec_m", "+ 记录（机械合并），同预算"), ("sem", "+ 记录（按内容合并），多读 2K"), ("sem_m", "+ 记录（按内容合并），同预算"), ("hr_m", "+ 离线高清记录，同预算（参照）")]
B = [("main", "只读视觉（细节库 A）"), ("rec_m", "+ 记录（机械合并），同预算"), ("other_m", "+ 别的视频记录（机械合并），同预算"), ("sem_m", "+ 记录（按内容合并），同预算"), ("other_sem_m", "+ 别的视频记录（按内容合并），同预算"), ("rec", "+ 记录（机械合并），多读 2K"), ("other", "+ 别的视频记录（机械合并），多读 2K")]
table("## 表 1：全部题", ids, A)
table("## 表 2：内容对照子集", oth, B)
ag = [i for i in ids if task[i] in AGG]; de = [i for i in ids if task[i] not in AGG]
print("\n## 表 3：关键配对差（全部 / 聚合类 / 细节类）")
for (Lx, a, Ly, b, nm, sub) in [(L, "sem_m", L, "rec_m", "按内容合并 − 机械合并（同预算）", ids), (L, "sem", L, "rec", "按内容合并 − 机械合并（多读 2K）", ids),
                                 (L, "rec_m", L, "other_m", "自己 − 别的视频（机械，同预算）", oth), (L, "sem_m", L, "other_sem_m", "自己 − 别的视频（按内容，同预算）", oth)]:
    s = [i for i in sub]; print("| %s | %s | %s | %s |" % (nm, boot(Lx, a, Ly, b, s), boot(Lx, a, Ly, b, [i for i in s if task[i] in AGG]), boot(Lx, a, Ly, b, [i for i in s if task[i] not in AGG])))
c17 = [i for i in ids if i in L17["rec_m"]]
for a, b, nm in [("rec_m", "rec_m", "帧变密 − ovo-17（机械，同预算，跨运行）"), ("rec", "rec", "帧变密 − ovo-17（机械，多读 2K，跨运行）"), ("main", "main", "只读视觉 本次 − ovo-17（跨运行）")]:
    print("| %s | %s | %s | %s |" % (nm, boot(L, a, L17, b, c17), boot(L, a, L17, b, [i for i in c17 if task[i] in AGG]), boot(L, a, L17, b, [i for i in c17 if task[i] not in AGG])))
recs = [json.load(open(f)) for f in glob.glob(R + "results/lvb_s18/rec/*.json")]; vs = sum(x["video_s"] for x in recs); ne = sum(x["n_events"] for x in recs)
print("\n开销：%d 个视频，每秒视频 写 %.3f、机械合并 %.3f、按内容合并 %.3f、读帧 %.3f、整体 %.3f GPU 秒；每事件 %.1f 对帧、%.0f 视觉 token、生成 %.0f token；碰到上限 %d 次；记录中位 %d / %d token" % (
    len(recs), sum(x["write_s"] for x in recs) / vs, sum(x["merge_s"] for x in recs) / vs, sum(x["merge_sem_s"] for x in recs) / vs, sum(x["decode_s"] for x in recs) / vs, sum(x["total_s"] for x in recs) / vs,
    sum(x["n_pairs"] for x in recs) / ne, sum(x["write_video_tok"] for x in recs) / ne, sum(x["write_gen_tok"] for x in recs) / ne, sum(x["write_hit_limit"] for x in recs),
    sorted(x["record_tok"] for x in recs)[len(recs) // 2], sorted(x["record_sem_tok"] for x in recs)[len(recs) // 2]))

