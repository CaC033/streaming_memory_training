
import csv, re, os, subprocess, sys
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
D=E+'/ovo_bench/analysis_unstuck_20261115/loop'
rd=csv.DictReader(open(E+'/ledger.csv', encoding='utf-8')); fn=rd.fieldnames; rows=list(rd)
def num(i):
    m=re.match(r'ovo-(\d+)$', i or ''); return int(m.group(1)) if m else None
def make(name, lo, upto, partial_fail=False):
    d=D+'/tmp_'+name; os.makedirs(d, exist_ok=True)
    out=[]
    for r in rows:
        r=dict(r); n=num(r['id'])
        if n and n>upto: continue
        if n and lo<=n<=124:
            r['direction']='段路（合并成一个方向）'
            if not r['level'].strip(): r['level']='2'
            if partial_fail and r['bar_met'].strip()=='partial': r['bar_met']='unclear'
        out.append(r)
    w=csv.DictWriter(open(d+'/ledger.csv','w',encoding='utf-8',newline=''), fieldnames=fn); w.writeheader(); w.writerows(out)
    p=subprocess.run([sys.executable, E+'/tools/check_loop.py', d], capture_output=True, text=True)
    lines=[l for l in (p.stdout+p.stderr).splitlines() if '段路（合并' in l or 'whole ledger' in l or l.startswith('WARN')]
    print('==',name,'(rows up to ovo-%d, merged from ovo-%d, partial_as_fail=%s)'%(upto,lo,partial_fail)); print('\n'.join(lines))
make('all78',78,124); make('all85',85,124); make('upto96',85,96); make('upto117',85,117); make('all85_partialfail',85,124,True)
