
import json, glob, collections, random
R = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
L = collections.defaultdict(dict); task = {}; vid = {}
for pat, ren in [("results/ovo_s19/kf_p*.jsonl", None), ("results/ovo_s19/storeA_M10240_p*.jsonl", "v10240")]:
    for f in glob.glob(R + pat):
        for l in open(f):
            r = json.loads(l)
            if r.get("kind") != "q": continue
            k = ren if ren else r["reading"]
            if ren and r["reading"] != "main": continue
            L[k][r["id"]] = r["correct"]; task[r["id"]] = r["task"]; vid[r["id"]] = r["video"]
BT = ["EPM", "HLD", "ASI"]; RT = ["STU", "OJR", "ATR", "FPD", "ACR", "OCR"]
def score(k, sub):
    tm = lambda ts: sum(100 * sum(L[k][i] for i in sub if task[i] == t) / sum(task[i] == t for i in sub) for t in ts) / len(ts)
    b, r_ = tm(BT), tm(RT); return b, r_, (b + r_) / 2, 100 * sum(L[k][i] for i in sub) / len(sub)
def boot(k, sub, n=2000):
    byv = collections.defaultdict(list)
    for i in sub: byv[vid[i]].append(i)
    vs = sorted(byv); rng = random.Random(0); out = []
    for _ in range(n):
        s = []
        for _ in vs: s += byv[rng.choice(vs)]
        if any(sum(task[i] == t for i in s) == 0 for t in BT + RT): continue
        out.append(score(k, s)[2] - score("main", s)[2])
    out.sort(); return out[int(.025 * len(out))], out[int(.975 * len(out))]
ids = sorted(set(L["main"]) & set(L["v10240"])); oth = sorted(set(ids) & set(L["other_m"]))
print("| 读法 | 回溯类（按任务平均） | 实时类（按任务平均） | **总分** | 总分 − 只读视觉 [95%区间] | 按题平均 |")
for k, nm in [("main", "只读视觉（细节库 A 每层 8192）"), ("v10240", "只读视觉（细节库 A 每层 10240）"), ("rec", "+ 记录，多读 2K"), ("rec_m", "+ 记录，同预算")]:
    b, r_, o, q = score(k, ids); ci = "" if k == "main" else "%+.1f [%+.1f, %+.1f]" % ((o - score("main", ids)[2],) + boot(k, ids))
    print("| %s | %.1f | %.1f | %.1f | %s | %.1f |" % (nm, b, r_, o, ci, q))
print("内容对照子集 %d 题:" % len(oth))
for k in ["main", "rec", "other", "rec_m", "other_m"]:
    b, r_, o, q = score(k, oth); print("  %s 回溯 %.1f 实时 %.1f 总分 %.1f" % (k, b, r_, o))
noh = [i for i in ids if task[i] != "HLD"]
BT2 = ["EPM", "ASI"]
for k in ["main", "rec", "rec_m"]:
    tm = lambda ts: sum(100 * sum(L[k][i] for i in noh if task[i] == t) / sum(task[i] == t for i in noh) for t in ts) / len(ts)
    print("不含幻觉检测", k, "回溯 %.1f 总分 %.1f" % (tm(BT2), (tm(BT2) + tm(RT)) / 2))

