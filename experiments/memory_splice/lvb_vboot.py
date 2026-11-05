"""LVBench store: paired differences with bootstrap over videos (questions within a video are correlated)."""
import json, glob, numpy as np, collections
rows=[]
for f in sorted(glob.glob('results/lvb_store/part*.jsonl')):
    for l in open(f):
        d=json.loads(l)
        if d.get('kind','q')=='q' and 'res' in d: rows.append(d)
seen=set(); R=[]
for d in rows:
    if d['uid'] in seen: continue
    seen.add(d['uid']); R.append(d)
conds=list(R[0]['res'])
L='ABCD'
corr={c:np.array([L[int(np.argmax(d['res'][c]))]==d['answer'] for d in R],float) for c in conds}
vid=np.array([d['video'] for d in R]); vids=sorted(set(vid))
idx={v:np.where(vid==v)[0] for v in vids}
print('questions',len(R),'videos',len(vids))
for c in conds: print(f'  {c:24s} {corr[c].mean():.3f}')
rng=np.random.default_rng(0)
def boot(a,b,mask=None):
    m=np.ones(len(R),bool) if mask is None else mask
    diff=corr[a]-corr[b]; est=diff[m].mean(); bs=[]
    for _ in range(5000):
        s=rng.choice(vids,len(vids)); ii=np.concatenate([idx[v][m[idx[v]]] for v in s])
        if len(ii): bs.append(diff[ii].mean())
    lo,hi=np.percentile(bs,[2.5,97.5]); return est,lo,hi
far=np.array([d['duration']-d['b']>=600 for d in R])
pairs=[('stored later-use 5%','window only'),('stored later-use 2%','window only'),('stored later-use 1%','window only'),('stored later-use 5%','stored random 5%'),('full KV','window only'),('full KV','stored later-use 5%')]
out=[]
for nm,m in [('all',None),('evidence >= 10 min before end',far)]:
    print('==',nm, int(far.sum()) if m is not None else len(R))
    for a,b in pairs:
        e,lo,hi=boot(a,b,m); print(f'  {a:22s} minus {b:22s} {e:+.3f} [{lo:+.3f}, {hi:+.3f}]')
        out.append(dict(subset=nm,a=a,b=b,diff=round(e,4),lo=round(lo,4),hi=round(hi,4)))
import csv
with open('results/lvb_store_paired_videoboot.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
