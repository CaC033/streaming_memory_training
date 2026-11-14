
import csv, json, glob, os, collections
B="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench"
A=B+"/analysis_ovo111/read_raw"
L=list(csv.DictReader(open(A+"/lvb_perq_aug.csv")))
clip={}
for f in glob.glob(B+"/results/r101/ab/*.jsonl"):
    for line in open(f):
        d=json.loads(line)
        if d.get("kind")!="q" or "ev1" not in d["lg"]: continue
        lg=d["lg"]["ev1"]; clip[str(d["id"])]=int(max(range(len(lg)),key=lambda i:lg[i])==d["gt"]-0)
# gt index base check
g0=L[0]
print("clip n",len(clip))
def gi(r,k): 
    try: return int(float(r[k]))
    except: return None
# check gt indexing: compare clip rate
print("clip acc", sum(clip.values()), "of", len(clip))
rows=[]
for r in L:
    c=clip.get(r["id"])
    rows.append(dict(id=r["id"],task=r["task"],sys=gi(r,"own"),none=gi(r,"carved_none"),oth=gi(r,"other"),r107none=gi(r,"r107_carved_none"),
        w30=gi(r,"own30_ev_top1"),w30o=gi(r,"oth30_ev_top1"),wev=gi(r,"own_ev_top1"),wall=gi(r,"own_all_top1"),clip=c,evlen=float(r["ev_b"])-float(r["ev_a"]),evpos=float(r["evpos"]),qonly=gi(r,"qonly")))
def table(rs,name):
    n=len(rs); print(f"\n### {name}: n={n}")
    cnt=collections.Counter()
    for x in rs:
        k=("段里有" if x["w30"] else "段里没有")+" / "+("证据片段能答对" if x["clip"] else "证据片段也答错" if x["clip"] is not None else "无片段结果")
        cnt[k]+=1
    for k,v in sorted(cnt.items()): print(f"| {k} | {v} |")
wrong=[x for x in rows if x["sys"]==0]; right=[x for x in rows if x["sys"]==1]
print("LVBench 314: own right",len(right),"wrong",len(wrong))
table(wrong,"LVBench 读本视频答错"); table(right,"LVBench 读本视频答对（对照组）")
# other-video WeMM control rate
print("\nWeMM 30s evidence top1: own",sum(x["w30"] for x in rows),"other",sum(x["w30o"] or 0 for x in rows))
print("wrong & w30=1 & other w30o=1:",sum(1 for x in wrong if x["w30"] and x["w30o"]))
# noise: no-read flips between ovo-107 and ovo-111 jobs
fl=sum(1 for x in rows if x["none"]!=x["r107none"]); print("no-read flips ovo107 vs ovo111 jobs:",fl)
fw=sum(1 for x in wrong if x["none"]!=x["r107none"]); print(" of which among own-wrong:",fw)
# task cross for key bucket
key=[x for x in wrong if x["w30"] and x["clip"]]
print("\nkey bucket (wrong, seg has, clip right) by task:",collections.Counter(x["task"] for x in key))
print("all wrong by task:",collections.Counter(x["task"] for x in wrong))
import statistics as st
for nm,grp in [("key",key),("wrong other",[x for x in wrong if not(x["w30"] and x["clip"])]),("right",right)]:
    print(nm,"median ev len",st.median([x["evlen"] for x in grp]),"median evpos",round(st.median([x["evpos"] for x in grp]),3))
# location-free
print("key bucket: wemm location-free top1",sum(x["wall"] for x in key),"/",len(key),"; no-read right in key",sum(x["none"] for x in key))
# VAL
V=list(csv.DictReader(open(A+"/val150_perq_aug.csv")))
seen={}
for r in sorted(V,key=lambda r:-int(r["is_target"])):
    seen.setdefault(r["id"],r)
V=list(seen.values()); print("\nVAL dedup",len(V))
for cond in ["keep2","del2","keep8"]:
    w=[r for r in V if gi(r,cond+"_own")==0]; rt=[r for r in V if gi(r,cond+"_own")==1]
    a=sum(gi(r,"own_ev_top1") for r in w); b=sum(gi(r,"own_ev_top1") for r in rt)
    ao=sum(gi(r,"oth_ev_top1") for r in w)
    nr=sum(1 for r in w if gi(r,"own_ev_top1") and gi(r,cond+"_none")==0)
    print(f"{cond}: own wrong {len(w)}; WeMM ev top1 among wrong {a} (other-video slot {ao}); among right {b}/{len(rt)}; wrong&seg has&no-read also wrong {nr}")

