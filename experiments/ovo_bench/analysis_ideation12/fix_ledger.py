
import csv, os
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'; os.chdir(E)
rows=list(csv.reader(open('ledger.csv'))); h=rows[0]; fi=h.index('folder'); ri=h.index('report_file')
for r in rows[1:]:
    if r[0] in ('ovo-28','ovo-33'):
        r[fi]='ovo_bench'
        if not r[ri].startswith('ovo_bench/'): r[ri]='ovo_bench/'+r[ri]
        print(r[0], r[fi], r[ri], os.path.exists(r[ri]))
with open('ledger.csv','w',newline='') as f: csv.writer(f).writerows(rows)
t=open('RUNNING.md').read()
key='| ideation 第 12 轮六张卡片的第一步（4 个子会话并行） |'
lines=t.split('\n')
for i,l in enumerate(lines):
    if key in l and l.rstrip().endswith('| 进行中 |'):
        lines[i]=l.rstrip()[:-len('| 进行中 |')]+'| 完成（ovo-28、29、30、33 否掉，ovo-31 mixed，ovo-32 前提通过；台账与 closed.md 已写） |'; print('running row done')
open('RUNNING.md','w').write('\n'.join(lines))

