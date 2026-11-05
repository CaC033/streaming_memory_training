
import csv, json, shutil, os
E="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments"; os.chdir(E)
shutil.copy("ledger.csv","ledger_backup_20261102_before_ovo41_45.csv")
hdr=next(csv.reader(open("ledger.csv"))); ids={r[0] for r in csv.reader(open("ledger.csv"))}
rows=[]
for n in [41,42,43,44,45]:
    p=f"ovo_bench/results/r{n}/_ledger_row.json"
    if not os.path.exists(p): print("missing",p); continue
    d=json.load(open(p))
    if d["id"] in ids: print("skip",d["id"]); continue
    d["folder"]="ovo_bench"
    rf=d.get("report_file","")
    if rf and not rf.startswith("ovo_bench/"): d["report_file"]="ovo_bench/"+rf
    d["frozen_md5"]=""
    rows.append([("" if d.get(h) is None else str(d.get(h))) for h in hdr])
with open("ledger.csv","a",newline="") as f: csv.writer(f).writerows(rows)
print("appended",[(r[0], r[hdr.index("verdict")]) for r in rows])
