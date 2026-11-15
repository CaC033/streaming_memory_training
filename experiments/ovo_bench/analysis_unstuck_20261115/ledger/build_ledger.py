
import json, csv, base64, sys, os
ANN=json.loads(base64.b64decode(open('ann.b64').read()).decode())
rows=json.load(open('ledger_rows.json'))
cols=['id','日期','测了什么（台账标题）','相对基线改了什么','关键配置（模型、数据、步数、学习率、种子、预算）','配置来源','数据与题数（台账）','是否全集（台账）','计分方式','结果（台账原文，含区间）','对照（台账原文）','当时结论（台账 verdict）','达到事先标准（bar_met）','GPU 小时','去字母偏好后的重算（rescore.py）','证据强度（本次评定）','矛盾与备注','报告文件']
out=[]
missing=[]
for r in rows:
    a=ANN.get(r['id'])
    if a is None: missing.append(r['id']); a=dict(chg='',cfg='',src='',score='',re='',ev='',note='')
    out.append([r['id'],r['date'],r['title'],a['chg'],a['cfg'],a['src'],(r['benchmark']+'；'+r['n']).strip('；'),r['full_set'],a['score'],r['main_result'],r['control_other'],r['verdict'],r['bar_met'],r['gpu_hours'],a['re'],a['ev'],a['note'],r['report_file']])
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
for i in ('ovo-77','ovo-81','ovo-92','ovo-94','ovo-105','ovo-115'):
    n=i.split('-')[1]; has=os.path.isdir(f'{B}/results/r{n}')
    note={'ovo-115':'协作者的编号，按任务书不查看（本项目的那次已改号为 ovo-116）','ovo-105':'ovo-104 报告里的“方案 A”编号；'+('有 results/r105 目录但未入账' if has else '无结果目录')}.get(i,('有 results/r%s 目录但未入账'%n) if has else '无结果目录、未入账')
    out.append([i,'','（ledger.csv 里没有这一行）']+['']*13+[note,''])
with open('ledger_segment_path.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(cols); w.writerows(out)
print('rows',len(out),'missing ann',missing,'unused ann',[k for k in ANN if k not in {r['id'] for r in rows}])
import collections
print(collections.Counter(a['ev'].split('（')[0].split('——')[0][:8] for a in ANN.values()))

