
import csv, json, re, sys
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
rows=list(csv.DictReader(open(E+'/ledger.csv',encoding='utf-8')))
def num(i):
    m=re.match(r'ovo-(\d+)',i); return int(m.group(1)) if m else -1
want=set([51,66,68,70,71,75,77])|set(range(78,125))
sel=[r for r in rows if r['id'].startswith('ovo-') and num(r['id']) in want]
json.dump(sel,open('ledger_rows.json','w'),ensure_ascii=False,indent=0)
print(len(rows),len(sel))
print([r['id'] for r in sel])
import collections
seg=[r for r in sel if num(r['id'])>=78]
print('seg rows',len(seg),'gpuh',sum(float(r['gpu_hours'] or 0) if re.match(r'^[0-9.]+$',r['gpu_hours'] or '') else 0 for r in seg))
print(collections.Counter(r['bar_met'] for r in seg))
print([ (r['id'],r['gpu_hours']) for r in seg if not re.match(r'^[0-9.]+$',r['gpu_hours'] or '')])
for r in sel:
    print(r['id'],'|',r['date'],'|',r['title'][:60],'|',r['benchmark'][:30],'|',r['n'],'|',r['full_set'],'|',r['verdict'],'|',r['bar_met'],'|',r['gpu_hours'],'|',r['report_file'].split('/')[-1][:50])

