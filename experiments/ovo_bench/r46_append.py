
import csv, json
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
row=json.load(open(E+'/ovo_bench/results/r46/_ledger_row.json'))
hdr=next(csv.reader(open(E+'/ledger.csv')))
assert set(hdr)==set(row), (set(hdr)^set(row))
ids=[r['id'] for r in csv.DictReader(open(E+'/ledger.csv'))]; assert 'ovo-46' not in ids and ids[-1]=='ovo-45'
raw=open(E+'/ledger.csv','rb').read(); assert raw.endswith(b'\n')
with open(E+'/ledger.csv','a',newline='') as f: csv.DictWriter(f, fieldnames=hdr).writerow(row)
print('appended', len(ids)+1)

