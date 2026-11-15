
import re,os
s=open('build_ledger.py').read()
old=s[s.index("for i in ('ovo-77'"):s.index("with open('ledger_segment_path.csv'")]
new="""B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
for i in ('ovo-77','ovo-81','ovo-92','ovo-94','ovo-105','ovo-115'):
    n=i.split('-')[1]; has=os.path.isdir(f'{B}/results/r{n}')
    note={'ovo-115':'协作者的编号，按任务书不查看（本项目的那次已改号为 ovo-116）','ovo-105':'ovo-104 报告里的“方案 A”编号；'+('有 results/r105 目录但未入账' if has else '无结果目录')}.get(i,('有 results/r%s 目录但未入账'%n) if has else '无结果目录、未入账')
    out.append([i,'','（ledger.csv 里没有这一行）']+['']*13+[note,''])
"""
s=s.replace(old,new); s=s.replace('import json, csv, base64, sys','import json, csv, base64, sys, os')
open('build_ledger.py','w').write(s)

