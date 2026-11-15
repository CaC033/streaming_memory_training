
import csv, re
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
src=open(E+'/tools/check_loop.py').read()
m=re.search(r'NOT_ATTEMPT\s*=.*', src); print(m.group(0))
rows=list(csv.DictReader(open(E+'/ledger.csv', encoding='utf-8')))
def num(i):
    m=re.match(r'ovo-(\d+)', i or '')
    return int(m.group(1)) if m else None
def failed(r): return r['bar_met'].strip().lower() in ('no','unclear','否','未定')
for lo in (78,85):
    sel=[r for r in rows if num(r['id']) is not None and lo<=num(r['id'])<=124]
    print('--- range ovo-%d..124: rows %d'%(lo,len(sel)))
    print(' verdicts:', {v:sum(1 for r in sel if r['verdict'].strip()==v) for v in sorted(set(r['verdict'].strip() for r in sel))})
    for mode in ('script rule (diagnostic rows skipped)','all rows'):
        if mode.startswith('script'):
            na=eval(m.group(0).split('=',1)[1])
            att=[r for r in sel if r['verdict'].strip() not in na]
        else: att=sel
        seq=[(r['id'],r['bar_met'].strip() or '-',failed(r)) for r in att]
        # latest run
        k=[]
        for i,b,f in reversed(seq):
            if not f: break
            k.append(i)
        # longest run
        best=[];cur=[]
        for i,b,f in seq:
            if f: cur.append(i)
            else:
                if len(cur)>len(best): best=cur
                cur=[]
        if len(cur)>len(best): best=cur
        # runs list
        runs=[];cur=[]
        for i,b,f in seq:
            if f: cur.append(i)
            else:
                if cur: runs.append(cur)
                runs.append('[%s:%s]'%(i,b)); cur=[]
        if cur: runs.append(cur)
        print(' mode:',mode,'| attempts',len(att),'| failed',sum(f for _,_,f in seq))
        print('  latest failed run:',len(k),k[::-1])
        print('  longest failed run:',len(best),best[0] if best else None,'..',best[-1] if best else None)
        print('  sequence:',' '.join((('F%d(%s..%s)'%(len(x),x[0].replace('ovo-',''),x[-1].replace('ovo-',''))) if isinstance(x,list) else x) for x in runs))
    lv=[r['level'] for r in sel]; print(' levels:',{l:lv.count(l) for l in set(lv)})
# same/other video control: how many rows mention 别的视频 with ≈
