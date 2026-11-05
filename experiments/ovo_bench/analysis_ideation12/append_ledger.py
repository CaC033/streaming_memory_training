
import json, csv, hashlib, os, shutil, io
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
os.chdir(E)
shutil.copy('ledger.csv','ledger_backup_20261101_before_run12_tests.csv')
hdr = next(csv.reader(open('ledger.csv')))
have = {r[0] for r in csv.reader(open('ledger.csv'))}
rows=[]
for n in [28,29,30,31,32,33]:
    d=json.load(open(f'ovo_bench/results/r{n}/_ledger_row.json'))
    if d['id'] in have: print('skip', d['id']); continue
    rf=d.get('report_file','')
    p = rf if os.path.exists(rf) else os.path.join('ovo_bench',rf) if os.path.exists(os.path.join('ovo_bench',rf)) else None
    if p is None:
        cand=[f for f in os.listdir('ovo_bench/reports') if f.startswith(f'{n}_')]; p='ovo_bench/reports/'+cand[0]; d['report_file']=p.replace('ovo_bench/','ovo_bench/reports/'.replace('reports/',''),1) if False else 'ovo_bench/reports/'+cand[0]
    d['frozen_md5']=hashlib.md5(open(p,'rb').read()).hexdigest()
    row=[str(d.get(k,'')) for k in hdr]
    rows.append(row); print(d['id'], d['verdict'], p, [k for k in hdr if k not in d])
with open('ledger.csv','a',newline='') as f:
    w=csv.writer(f); [w.writerow(r) for r in rows]
print('appended', len(rows))

