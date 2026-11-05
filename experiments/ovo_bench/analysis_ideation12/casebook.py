
import json, glob, os, collections, random, re, numpy as np
random.seed(13)
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
rows={r['id']:r for r in json.load(open(E+'/ovo_bench/analysis_ideation12/err_rows.json'))}
Q={}
for line in open(E+'/ovo_bench/data/lvb_full_stream.jsonl'):
    d=json.loads(line); Q[d['id']]=d
EV2={}
for f in glob.glob(E+'/memory_splice/results/lvb_evonly/p*.jsonl'):
    for line in open(f):
        x=json.loads(line); gt='ABCDEFGH'.index(x['answer'])
        if 'evidence only, 2 fps, 448x336' in x['res']: EV2[int(x['uid'])]=int(np.argmax(x['res']['evidence only, 2 fps, 448x336'])==gt)
CAP={}
for f in glob.glob(E+'/memory_splice/results/lvb_cap_hr/*.json'):
    try: d=json.load(open(f))
    except: continue
    caps=d.get('captions') or d.get('caps') or d.get('texts')
    if caps is None:
        for k,v in d.items():
            if isinstance(v,list) and v and isinstance(v[0],str): caps=v; break
    CAP[d['video']]=(d['chunk_times'], caps)
def cat(r):
    if r['A']==1: return 'A_right'
    if r['stable']==0: return '0'
    if r['F']==1:
        if r['nb'] is None: return '1?'
        return '1a' if r['nb']==0 else ('1b' if r['B']==1 else '1c')
    if r['EV'] is None: return '2?'
    return '2a' if r['EV']==1 else '2b'
for r in rows.values(): r['cat']=cat(r)
def norm(s): return re.sub(r'[^a-z0-9 ]',' ',s.lower())
def capfor(i):
    q=Q[i]; v=q['video_rel']
    if v not in CAP or q.get('ev_a') is None: return None
    times,caps=CAP[v]
    if not caps: return None
    a,b=q['ev_a']-8,q['ev_b']+8
    return ' | '.join(f'[{int(t0)}-{int(t1)}s] {c}' for (t0,t1),c in zip(times,caps) if t1>=a and t0<=b)
def hit(text, s):
    toks=[t for t in norm(s).split() if len(t)>2 and t not in ('the','and','with','from','that','this')]
    return bool(toks) and all(t in norm(text) for t in toks)
out=[]
out.append('# 两类难题的案例集（第 13 轮输入，2026-11-01）\n')
for k,name in [('2a','全存答错、只给答案片段答对（被长视频干扰）'),('2b','全存答错、只给答案片段也答错（在这个画质下做不到）'),('1c','全存答对、现方法存了答案时段的条目但放大也答不对')]:
    rr=[r for r in rows.values() if r['cat']==k]
    e2=[EV2[r['id']] for r in rr if r['id'] in EV2]
    ch=[]; dh=[]
    for r in rr:
        t=capfor(r['id']); q=Q[r['id']]
        if not t: continue
        ch.append(hit(t,q['options'][q['gt']])); dh.append(np.mean([hit(t,o) for j,o in enumerate(q['options']) if j!=q['gt']]))
    tasks=collections.Counter(r['task'] for r in rr)
    spans=[r['span'] for r in rr if r['span'] is not None]; ages=[r['age'] for r in rr if r['age'] is not None]
    out.append(f'\n## {k}：{name}（{len(rr)} 题）\n')
    out.append(f'- 题型：{dict(tasks.most_common())}\n- 答案时段长度中位 {np.median(spans):.0f} 秒（>120 秒的占 {np.mean([s>120 for s in spans]):.2f}）；距提问中位 {np.median(ages)/60:.0f} 分钟；视频长度中位 {np.median([r["dur"] for r in rr])/60:.0f} 分钟\n')
    if e2: out.append(f'- 只给答案片段时把 1 fps 320×240 换成 2 fps 448×336：{sum(e2)}/{len(e2)} 题答对（{100*np.mean(e2):.0f}%）\n')
    if ch: out.append(f'- 高清 16 秒描述（1152×640）在答案时段里写出正确选项的词：{100*np.mean(ch):.0f}%（错误选项的平均匹配率 {100*np.mean(dh):.0f}%，作对照）；有描述的题 {len(ch)}\n')
    samp=[]; by=collections.defaultdict(list)
    for r in rr: by[r['task']].append(r)
    while len(samp)<min(25,len(rr)):
        for t in list(by):
            if by[t] and len(samp)<25: samp.append(by[t].pop(random.randrange(len(by[t]))))
    out.append('\n### 案例（不列选项，只列正确答案）\n')
    for n,r in enumerate(samp,1):
        q=Q[r['id']]; t=capfor(r['id'])
        out.append(f"{n}. [{r['task']}] 问题：{q['question']}\n   正确答案：{q['options'][q['gt']]}\n   视频 {q['duration']/60:.0f} 分钟；答案时段 {q['ev_a']}–{q['ev_b']} 秒（长 {r['span']:.0f} 秒），距提问 {r['age']/60:.0f} 分钟\n   对错：现方法 {r['A']}，全存 {r['F']}，只给片段 1fps {r['EV']}，2fps 高一点的画质 {EV2.get(r['id'],'无')}，只给问题 {r['QO']}，答案条目放大 {r['B']}\n   高清描述（答案时段 ±8 秒）：{(t or '无')[:700]}\n")
open(E+'/ovo_bench/analysis_ideation12/casebook_run13.md','w').write(''.join(out))
print(''.join(out[:12]))

