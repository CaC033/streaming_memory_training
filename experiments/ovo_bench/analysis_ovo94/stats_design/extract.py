
import json, glob, os, csv, gzip, base64, io
R="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results"
runs={"r84":"r84/v","r86":"r86/v","r88":"r88/v","r89":"r89/v","r91":"r91/lvb/v","r93":"r93/v","r90m8":"r90/lvb_m8/v","r90m1":"r90/lvb_m1/v"}
out=io.StringIO(); w=csv.writer(out)
w.writerow(["run","key","video","id","task","gt","pred","margin","s0","s1","s2","s3"])
meta=[]
for run,d in runs.items():
    for f in sorted(glob.glob(f"{R}/{d}/*.jsonl")):
        for line in open(f):
            o=json.loads(line)
            if o.get("kind")=="q":
                for k,s in o["lg"].items():
                    gt=o["gt"]; pred=max(range(4),key=lambda i:s[i])
                    m=s[gt]-max(s[i] for i in range(4) if i!=gt)
                    w.writerow([run,k,o["video"],o["id"],o.get("task"),gt,pred,round(m,4)]+s)
            elif o.get("kind")=="video":
                meta.append({"run":run,"video":o["video"],"gpu":o.get("gpu"),"host":o.get("host"),"keys":[k for k in o if k not in("info",)]})
b=gzip.compress(out.getvalue().encode())
open("/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo94/stats_design/perq_all.csv.gz","wb").write(b)
json.dump(meta,open("/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo94/stats_design/video_meta.json","w"))
s=base64.b64encode(b).decode(); print(len(s))

