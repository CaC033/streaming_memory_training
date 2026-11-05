
import csv, json, shutil, os
E="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments"; os.chdir(E)
shutil.copy("ledger.csv","ledger_backup_20261101_before_ovo38.csv")
hdr=next(csv.reader(open("ledger.csv"))); ids={r[0] for r in csv.reader(open("ledger.csv"))}
d=json.load(open("ovo_bench/results/r38/_ledger_row.json"))
assert d["id"]=="ovo-38" and d["id"] not in ids
d["folder"]="ovo_bench"
rf=d.get("report_file","")
if rf and not rf.startswith("ovo_bench/"): d["report_file"]="ovo_bench/"+rf
d["frozen_md5"]=""
with open("ledger.csv","a",newline="") as f: csv.writer(f).writerow([("" if d.get(h) is None else str(d.get(h))) for h in hdr])
print("appended ovo-38", d.get("verdict"), d.get("gpu_hours"))
