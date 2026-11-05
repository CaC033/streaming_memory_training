
import csv, os, hashlib
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'; os.chdir(E)
rows=list(csv.reader(open('ledger.csv'))); h=rows[0]; mi=h.index('frozen_md5'); ri=h.index('report_file')
for r in rows[1:]:
    if r[0] in ('ovo-24','ovo-25','ovo-28','ovo-29','ovo-30','ovo-31','ovo-32','ovo-33'):
        b=open(r[ri],'rb').read(); whole=hashlib.md5(b).hexdigest()
        if r[0] in ('ovo-24','ovo-25') and r[mi]!=whole:
            print(r[0],'ledger md5 is NOT the whole-file md5 -> real edit, leave it'); continue
        print(r[0],'clearing (ledger md5 == whole-file md5)' if r[mi]==whole else 'clearing'); r[mi]=''
with open('ledger.csv','w',newline='') as f: csv.writer(f).writerows(rows)

