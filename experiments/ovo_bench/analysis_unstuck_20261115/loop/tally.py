
import csv, re
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
rows=list(csv.DictReader(open(E+'/ledger.csv', encoding='utf-8')))
def num(i):
    m=re.match(r'ovo-(\d+)$', i or ''); return int(m.group(1)) if m else None
by={num(r['id']):r for r in rows if num(r['id'])}
def g(r):
    try: return float(r['gpu_hours'] or 0)
    except: return 0.0
def runs(sel, fail):
    out=[];cur=[]
    for r in sel:
        if fail(r): cur.append(r['id'])
        else:
            if cur: out.append(cur)
            cur=[]
    if cur: out.append(cur)
    # latest
    k=[]
    for r in reversed(sel):
        if not fail(r): break
        k.append(r['id'])
    return out,k[::-1]
f_script=lambda r: r['bar_met'].strip().lower() in ('no','unclear')
f_strict=lambda r: r['bar_met'].strip().lower() in ('no','unclear','partial')
for lo in (78,85):
    sel=[r for r in rows if num(r['id']) and lo<=num(r['id'])<=124]
    print('range ovo-%d..124 rows=%d gpu=%.1f'%(lo,len(sel),sum(g(r) for r in sel)), {b:sum(1 for r in sel if r['bar_met'].strip()==b) for b in ['no','yes','partial','n/a','']})
    for name,f in (('script rule(no/unclear)',f_script),('partial also counted as fail',f_strict)):
        o,k=runs(sel,f)
        print('  ',name,': fail runs =',[(len(x),x[0],x[-1]) for x in o],'| latest run',len(k),k)
# classes
selfpick=[85,86,88,89,90,91,93,95,98,99,104,106,107,110,111,112,113,114,116,119,123]
oracle=[79,97,117,118,120,121,122]
print('must-find-by-itself rows:',len(selfpick),'bar_met:',[(i,by[i]['bar_met']) for i in selfpick if by[i]['bar_met']!='no'] or 'all no','gpu=%.1f'%sum(g(by[i]) for i in selfpick))
print('evidence-position-given rows:',[(i,by[i]['bar_met']) for i in oracle])
print('yes rows:',[(num(r['id']),r['level']) for r in rows if num(r['id']) and 78<=num(r['id'])<=124 and r['bar_met']=='yes'])
print('level by id range: L2 ids',[i for i in sorted(by) if 78<=i<=124 and by[i]['level']=='2'][:1],'..',[i for i in sorted(by) if 78<=i<=124 and by[i]['level']=='2'][-1:], '| L1 ids',[i for i in sorted(by) if 78<=i<=124 and by[i]['level']=='1'][:1],'..',[i for i in sorted(by) if 78<=i<=124 and by[i]['level']=='1'][-1:])
print('missing ids in 78..124:',[i for i in range(78,125) if i not in by])
print('ovo-68/71/75 :',[(i,by[i]['bar_met'],by[i]['direction'],by[i]['verdict'][:80]) for i in (68,71,75) if i in by])
import os,time
print('STATE mtime',time.strftime('%Y-%m-%d %H:%M',time.localtime(os.path.getmtime(E+'/STATE.md'))),'SYNTHESIS mtime',time.strftime('%Y-%m-%d %H:%M',time.localtime(os.path.getmtime(E+'/SYNTHESIS.md'))))
print('SYNTHESIS mentions 段路/片段:', sum(1 for l in open(E+'/SYNTHESIS.md',encoding='utf-8') if ('段路' in l or '片段' in l or 'WeMM' in l)))
