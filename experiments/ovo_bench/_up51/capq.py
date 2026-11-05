
import json
q=json.load(open('data/qsel51.json'))['q']; Q={x['id']:x for x in map(json.loads,open('data/lvb_full_stream.jsonl'))}
out=[]
cache={}
for k,s in q.items():
    x=Q[int(k)]; v=x['video_rel']
    if v not in cache: cache[v]=json.load(open('../memory_splice/results/lvb_cap_hr/%s.json'%v))
    d=cache[v]; a,b=float(x['ev_a']),float(x['ev_b'])
    caps=[(t,c) for t,c in zip(d['chunk_times'],d['captions']) if t[1]>a-2 and t[0]<b+2]
    out.append(dict(id=int(k),grp=s['grp'],task=s['task'],video=v,q=x['question'],opts=x['options'],gt=x['gt'],a=a,b=b,rt=x['realtime'],caps=caps))
print(json.dumps(out))

