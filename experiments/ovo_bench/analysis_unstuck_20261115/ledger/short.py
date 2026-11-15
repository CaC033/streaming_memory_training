
import csv
R=list(csv.DictReader(open('ledger_segment_path.csv',encoding='utf-8-sig')))
keys=['ovo-70','ovo-71','ovo-79','ovo-82','ovo-83','ovo-86','ovo-89','ovo-96','ovo-97','ovo-98','ovo-99','ovo-100','ovo-101','ovo-103','ovo-104','ovo-106','ovo-107','ovo-108','ovo-111','ovo-116','ovo-118','ovo-119','ovo-122','ovo-123']
L=['| 编号 | 相对基线改了什么 | 模型 / 计分 | 重算后的主要数字（314 题，区间为按 20 个视频重采样的 95% 区间） | 证据强度 |','|---|---|---|---|---|']
for r in R:
    if r['id'] in keys:
        model=r['关键配置（模型、数据、步数、学习率、种子、预算）'].split('；')[0]
        L.append('| %s | %s | %s；%s | %s | %s |'%(r['id'],r['相对基线改了什么'],model,r['计分方式'],r['去字母偏好后的重算（rescore.py）'],r['证据强度（本次评定）']))
open('short_table.md','w',encoding='utf-8').write('\n'.join(L)+'\n')
print(len(L)-2)
import collections
seg=[r for r in R if r['id'].startswith('ovo-') and r['日期'] and int(r['id'].split('-')[1])>=78]
c=collections.Counter()
for r in seg:
    e=r['证据强度（本次评定）']
    c['含“未定”' if '未定' in e else ('强' if e.startswith('强') or '：强' in e else ('诊断' if e.startswith('诊断') else '中'))]+=1
print(len(seg),dict(c)); print(collections.Counter(r['计分方式'][:12] for r in seg))
print(collections.Counter(r['配置来源'].startswith('代码') for r in R if r['日期']))

