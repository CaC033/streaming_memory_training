
import json, glob, numpy as np, re, csv
R = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/lvb_s18/rec/"
def spans(rec):
    out = []
    for l in rec.split("\n"):
        m = re.match(r"From (\d+):(\d+) to (\d+):(\d+):", l)
        if m: a = int(m[1]) * 60 + int(m[2]); b = int(m[3]) * 60 + int(m[4]); out.append(max(1, b - a))
    return out
S = {"A": [], "B": []}
for f in glob.glob(R + "*.json"):
    x = json.load(open(f)); T = x["video_s"]
    for k, rec, lev in [("A", x["record"], x["levels"]), ("B", x["record_sem"], x["levels_sem"])]:
        sp = spans(rec)
        if not sp: continue
        S[k].append(dict(n=len(sp), mx=max(sp) / T, med=np.median(sp), lev=max(lev), top=sorted(sp)[-1] / sum(sp), recent=sum(s for s in sp[-4:])))
for k in "AB":
    d = S[k]; g = lambda key: np.median([r[key] for r in d])
    print(k, "videos", len(d), "items median %.0f" % g("n"), "median item span %.0f s" % g("med"), "largest item share of video %.2f" % g("mx"), "max rewrite depth %.0f" % g("lev"))
L = list(csv.DictReader(open("/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ledger.csv")))
for r in L:
    if "OVO" in r["benchmark"] or "ovo-bench" in r["benchmark"].lower():
        print(r["id"], r["benchmark"], r["n"], "|", r["title"][:70], "|", r["main_result"][:150], "|", r["verdict"])

