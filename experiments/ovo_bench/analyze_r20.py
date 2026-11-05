
import json, glob, collections, random
R = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
def load(pat):
    L = collections.defaultdict(dict); task = {}; vid = {}
    for f in glob.glob(R + pat):
        for l in open(f):
            r = json.loads(l)
            if r.get("kind") == "q": L[r["reading"]][r["id"]] = r["correct"]; task[r["id"]] = r["task"]; vid[r["id"]] = r["video"]
    return L, task, vid
NAMES = [("main", "只读视觉（细节库 A）"), ("rec", "+ 记录，多读 2K"), ("rec_m", "+ 记录，同预算（删最低分）"), ("hint", "+ 提醒式开头，多读 2K"), ("hint_m", "+ 提醒式开头，同预算（删最低分）"), ("old_m", "+ 记录，同预算（删最旧）"), ("old_hint_m", "+ 提醒式开头，同预算（删最旧）")]
PAIRS = [("rec_m", "other_m", "原开头，删最低分"), ("hint_m", "other_hint_m", "提醒式开头，删最低分"), ("old_hint_m", "other_old_hint_m", "提醒式开头，删最旧")]
def boot(L, vid, a, b, sub, f=None, n=2000):
    byv = collections.defaultdict(list)
    for i in sub: byv[vid[i]].append(i)
    vs = sorted(byv); rng = random.Random(0); out = []
    f = f or (lambda k, s: 100 * sum(L[k][i] for i in s) / len(s))
    for _ in range(n):
        s = []
        for _ in vs: s += byv[rng.choice(vs)]
        try: out.append(f(a, s) - f(b, s))
        except ZeroDivisionError: pass
    out.sort(); return "%+.1f [%+.1f, %+.1f]" % (f(a, sub) - f(b, sub), out[int(.025 * len(out))], out[int(.975 * len(out))])
# ---------------- LVBench
L, task, vid = load("results/r20/lvb_p*.jsonl"); AGG = {"event understanding", "temporal grounding", "summarization"}
ids = sorted(L["main"]); oth = sorted(L["other_m"])
T = [("event understanding", "事件理解"), ("temporal grounding", "时间定位"), ("summarization", "总结"), ("entity recognition", "实体识别"), ("key information retrieval", "关键信息"), ("reasoning", "推理")]
G = [("全部", lambda t: True), ("聚合类", lambda t: t in AGG), ("细节类", lambda t: t not in AGG)] + [(z, (lambda e: (lambda t: t == e))(e)) for e, z in T]
print("LVBench readings", {k: len(v) for k, v in L.items()})
subs = [[i for i in ids if fn(task[i])] for _, fn in G]
print("\n## LVBench：全部 %d 题（准确率 %%，括号内为相对只读视觉的差）" % len(ids))
print("| 读法 | " + " | ".join("%s (%d)" % (g, len(s)) for (g, _), s in zip(G, subs)) + " |"); print("|---" * (len(G) + 1) + "|")
for k, nm in NAMES:
    cells = []
    for s in subs:
        a = 100 * sum(L[k][i] for i in s) / len(s); m = 100 * sum(L["main"][i] for i in s) / len(s); cells.append("%.1f" % a if k == "main" else "%.1f (%+.1f)" % (a, a - m))
    print("| %s | " % nm + " | ".join(cells) + " |")
print("\n| LVBench 读法 − 只读视觉 | 全部 | 聚合类 | 细节类 |"); print("|---|---|---|---|")
for k, nm in NAMES[1:]: print("| %s | %s | %s | %s |" % (nm, boot(L, vid, k, "main", subs[0]), boot(L, vid, k, "main", subs[1]), boot(L, vid, k, "main", subs[2])))
print("\n| LVBench 自己 − 别的视频（%d 题） | 全部 | 聚合类 | 细节类 |" % len(oth)); print("|---|---|---|---|")
for a, b, nm in PAIRS:
    print("| %s | %s | %s | %s |" % (nm, boot(L, vid, a, b, oth), boot(L, vid, a, b, [i for i in oth if task[i] in AGG]), boot(L, vid, a, b, [i for i in oth if task[i] not in AGG])))
# ---------------- OVO
L, task, vid = load("results/r20/ovo_p*.jsonl"); BT = ["EPM", "HLD", "ASI"]; RT = ["STU", "OJR", "ATR", "FPD", "ACR", "OCR"]
ZH = {"EPM": "情节记忆", "HLD": "幻觉检测", "ASI": "动作顺序", "STU": "时空理解", "OJR": "物体识别", "ATR": "属性识别", "FPD": "未来预测", "ACR": "动作识别", "OCR": "文字识别"}
ids = sorted(L["main"]); oth = sorted(L["other_m"])
print("\nOVO readings", {k: len(v) for k, v in L.items()})
def tm(k, s, ts): return sum(100 * sum(L[k][i] for i in s if task[i] == t) / sum(task[i] == t for i in s) for t in ts) / len(ts)
def total(k, s): return (tm(k, s, BT) + tm(k, s, RT)) / 2
print("\n## OVO-Bench：全部 %d 题（回溯 / 实时按任务平均，总分 = 两者平均）" % len(ids))
print("| 读法 | **总分** | 回溯类 | 实时类 | " + " | ".join(ZH[t] for t in BT + RT) + " |"); print("|---" * (4 + len(BT + RT)) + "|")
for k, nm in NAMES:
    m0 = total("main", ids)
    cells = ["%.1f" % total(k, ids) + ("" if k == "main" else " (%+.1f)" % (total(k, ids) - m0)), "%.1f" % tm(k, ids, BT), "%.1f" % tm(k, ids, RT)]
    for t in BT + RT:
        s = [i for i in ids if task[i] == t]; a = 100 * sum(L[k][i] for i in s) / len(s); m = 100 * sum(L["main"][i] for i in s) / len(s)
        cells.append("%.1f" % a if k == "main" else "%.1f (%+.1f)" % (a, a - m))
    print("| %s | " % nm + " | ".join(cells) + " |")
print("\n| OVO 读法 − 只读视觉 | 总分 | 回溯类（按题） | 实时类（按题） |"); print("|---|---|---|---|")
bs = [i for i in ids if task[i] in BT]; rs = [i for i in ids if task[i] in RT]
for k, nm in NAMES[1:]: print("| %s | %s | %s | %s |" % (nm, boot(L, vid, k, "main", ids, total), boot(L, vid, k, "main", bs), boot(L, vid, k, "main", rs)))
print("\n| OVO 自己 − 别的视频（%d 题） | 总分 | 回溯类 | 实时类 |" % len(oth)); print("|---|---|---|---|")
for a, b, nm in PAIRS:
    print("| %s | %s | %s | %s |" % (nm, boot(L, vid, a, b, oth, total), boot(L, vid, a, b, [i for i in oth if task[i] in BT]), boot(L, vid, a, b, [i for i in oth if task[i] in RT])))

