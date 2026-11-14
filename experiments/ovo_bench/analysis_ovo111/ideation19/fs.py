
import csv, json, glob, random, collections
B="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench"
A=B+"/analysis_ovo111/read_raw"
clip={}
for f in glob.glob(B+"/results/r101/ab/*.jsonl"):
    for line in open(f):
        d=json.loads(line)
        if d.get("kind")=="q" and "ev1" in d["lg"]:
            lg=d["lg"]["ev1"]; clip[str(d["id"])]=int(max(range(len(lg)),key=lambda i:lg[i])==d["gt"])
def gi(r,k):
    try: return int(float(r[k]))
    except: return None
L=list(csv.DictReader(open(A+"/lvb_perq_aug.csv")))
random.seed(19)
def opts(r): return [o.strip() for o in r["options"].split(" | ")]
def longest(r,i):
    o=opts(r); m=max(len(x) for x in o); return len(o[i])==m
key=[r for r in L if gi(r,"own")==0 and gi(r,"own30_ev_top1")==1 and clip.get(r["id"])==1]
harm=[r for r in key if gi(r,"carved_none")==1]; never=[r for r in key if gi(r,"carved_none")==0]
pick=random.sample(harm,6)+random.sample(never,6)
yn=lambda v:"对" if v==1 else "错"
out=["# 失败样例（LVBench，读本视频的段时答错；证据片段的 30 秒摘要按 WeMM 相似度把正确答案排第一；只给证据片段原画面时能答对）",""]
for k,r in enumerate(pick,1):
    o=opts(r); gt=int(r["gt"]); op=gi(r,"own_pred")
    out.append(f"{k}. 题型：{r['task']}；证据在视频的 {float(r['ev_a']):.0f}–{float(r['ev_b']):.0f} 秒，视频长 {float(r['dur'])/60:.0f} 分钟，提问在视频结尾")
    out.append(f"   问题：{r['question']}")
    out.append(f"   正确答案：{o[gt]}")
    out.append(f"   只给问题 {yn(gi(r,'qonly'))}｜不读段摘要 {yn(gi(r,'carved_none'))}｜读本视频的段摘要 {yn(gi(r,'own'))}（选了“{o[op]}”，{'是' if longest(r,op) else '不是'}最长选项）｜读别的视频的段摘要 {yn(gi(r,'other'))}｜只给证据片段原画面 {yn(clip.get(r['id']))}")
    out.append(f"   该时刻的段摘要里有答案吗：本视频证据段把正确答案排第一 {'是' if gi(r,'own30_ev_top1') else '否'}；别的视频同位置的段 {'是' if gi(r,'oth30_ev_top1') else '否'}")
V=list(csv.DictReader(open(A+"/val150_perq_aug.csv"))); seen={}
for r in sorted(V,key=lambda r:-int(r["is_target"])): seen.setdefault(r["id"],r)
V=list(seen.values())
vk=[r for r in V if gi(r,"del2_own")==0 and gi(r,"own_ev_top1")==1 and gi(r,"del2_none")==0]
out+=["","# 失败样例（训练同分布的验证流；证据时刻的细节画面已从记忆里删掉，只剩段摘要；段摘要里有答案，仍答错）",""]
for k,r in enumerate(random.sample(vk,6),13):
    o=opts(r); gt=int(r["gt"]); op=gi(r,"del2_own_pred")
    out.append(f"{k}. 类型：{r['type']}；证据距提问 {float(r['dist'])/60:.0f} 分钟")
    out.append(f"   问题：{r['question']}")
    out.append(f"   正确答案：{o[gt]}")
    out.append(f"   只给问题 {yn(gi(r,'qonly'))}｜不读段摘要 {yn(gi(r,'del2_none'))}｜读本视频段摘要 {yn(gi(r,'del2_own'))}（选了“{o[op]}”，{'是' if longest(r,op) else '不是'}最长选项）｜读别的视频段摘要 {yn(gi(r,'del2_other'))}")
open(B+"/analysis_ovo111/ideation19/failure_samples.md","w").write("\n".join(out))
print("\n".join(out))

