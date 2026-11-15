
import csv, re, json, sys
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
rows=list(csv.DictReader(open(E+'/ledger.csv', encoding='utf-8')))
def num(i):
    m=re.match(r'ovo-(\d+)', i or '')
    return int(m.group(1)) if m else None
sel=[r for r in rows if num(r['id']) is not None and 78<=num(r['id'])<=124]
print('n rows', len(sel))
from collections import Counter
print('bar_met', Counter(r['bar_met'] for r in sel))
print('level', Counter(r['level'] for r in sel))
print('distinct directions', len(set(r['direction'] for r in sel)))
g=0.0
for r in sel:
    try: g+=float(r['gpu_hours'] or 0)
    except: pass
print('gpu_hours', round(g,1))
out=open(E+'/ovo_bench/analysis_unstuck_20261115/loop/ledger_78_124.txt','w',encoding='utf-8')
for r in sel:
    out.write('### %s | %s | level=%s | bar_met=%s | gpu=%s | n=%s\n'%(r['id'],r['date'],r['level'],r['bar_met'],r['gpu_hours'],r['n']))
    for k in ['title','tests','main_result','control_other','verdict','direction']:
        out.write('  [%s] %s\n'%(k,(r[k] or '').replace('\n',' ')))
    out.write('\n')
out.close()
# compact table
for r in sel:
    print(r['id'], r['date'], 'L'+r['level'], r['bar_met'], r['gpu_hours'], '|', r['title'][:60].replace('\n',' '))
