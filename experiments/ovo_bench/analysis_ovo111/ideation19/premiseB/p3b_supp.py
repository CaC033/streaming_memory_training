
import json, re, collections, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
QA=json.load(open(f'{B}/data/vmt/qa_final.json')); tr=[x for x in QA if x['split']=='train' and x['fmt']=='mc']
tok=lambda s: re.findall(r"[a-z0-9']+", s.lower()); norm=lambda s:' '.join(tok(s))
print('# 任务 3 补充')
for f in ['qa_time.json','streams_train.json']:
    try:
        L=json.load(open(f'{B}/data/vmt/{f}')); n=len(L)
        if f.startswith('streams'): ids={q['id'] for s in L for q in s['qs']}; print(f'- {f}: {n} 条流，题 {len(ids)}')
        else: print(f'- {f}: {n} 条；fmt', collections.Counter(x.get('fmt') for x in L).most_common(4), '；split', collections.Counter(x.get('split') for x in L).most_common(3))
    except Exception as e: print(f, e)
# yes/no definitions
def first(o): t=tok(o); return t[0] if t else ''
d1=[x for x in tr if all(norm(o) in ('yes','no') for o in x['options'])]
d2=[x for x in tr if {first(o) for o in x['options']}<= {'yes','no'} and len({first(o) for o in x['options']})==2]
d3=[x for x in tr if any(first(o) in ('yes','no') for o in x['options'])]
for nm,X in (('选项全是 Yes/No',d1),('每个选项以 Yes/No 开头',d2),('至少一个选项以 Yes/No 开头',d3)):
    nno=sum(first(x['options'][x['gt']])=='no' for x in X); print(f'- 训练池有没有类（{nm}）：{len(X)} 题，答案以 No 开头 {nno}')
# existence-type questions by wording
ex=[x for x in tr if re.match(r'^(is|are|does|do|did|was|were|can|has|have)\b', x['question'].strip().lower())]
print(f'- 问题以 is/are/does/do/... 开头的是非问句：{len(ex)} 题；其中选项以 Yes/No 开头的 {sum(first(x["options"][0]) in ("yes","no") for x in ex)}')
# constructible rotation groups: same question text, >=4 videos with distinct correct-answer texts
GQ=collections.defaultdict(dict)
for x in tr:
    if len(x['options'])!=4: continue
    GQ[norm(x['question'])].setdefault(x['stem'], x)
ng=0; nq=0; ntext=0; lens=[]
for k,g in GQ.items():
    by_ans={}
    for v,x in g.items(): by_ans.setdefault(norm(x['options'][x['gt']]), x)
    m=len(by_ans)//4
    if m: ntext+=1; ng+=m; nq+=4*m
print(f'- 用“同一问题文字、不同视频的正确答案互作选项”构造四视频轮换组：可用问题文字 {ntext} 种，可组 {ng} 组，覆盖 {nq} 题（每题只用一次；每组里每个视频的正确答案就是它自己的那条，最长选项在 4 个视频里各对一次）')
GQ2=collections.defaultdict(dict)
for x in tr:
    if len(x['options'])!=4: continue
    GQ2[(x['type'],norm(x['question']))].setdefault(x['stem'],x)

