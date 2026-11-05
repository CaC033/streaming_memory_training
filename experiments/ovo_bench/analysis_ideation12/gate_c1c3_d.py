
import json, glob, collections, numpy as np
exec(open('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation12/gate_c1c3_c.py').read().split('# ---------- M5')[0].split("print('comparability")[0])
rng=np.random.default_rng(3)
P3=[i for i in F if F[i]['3']==1 and i in rows]
vids=collections.defaultdict(list)
for i in P3: vids[rows[i]['video']].append(i)
V=list(vids)
def stats(ii):
    lo=[i for i in ii if pre(i)<3]; hi=[i for i in ii if pre(i)>=3]
    s1=np.mean([1-F[i]['1'] for i in hi])-np.mean([1-F[i]['1'] for i in lo])
    sA=np.mean([1-F[i]['A'] for i in hi])-np.mean([1-F[i]['A'] for i in lo])
    return s1-sA, (s1-sA)/s1 if s1>0.02 else np.nan
pt=stats(P3); bs=np.array([stats([j for k in rng.choice(len(V),len(V)) for j in vids[V[k]]]) for _ in range(2000)])
print('encoding part of the 3-min step (cell1 step - cellA step): %+.3f [%+.3f,%+.3f]; share of step %.2f [%.2f,%.2f]'%(pt[0],*np.nanpercentile(bs[:,0],[2.5,97.5]),pt[1],*np.nanpercentile(bs[:,1],[2.5,97.5])))
# A-1 trend with log pre among pre>=3 (all 974), video bootstrap
ii=[i for i in F if i in rows and pre(i)>=3]
x=np.log([pre(i) for i in ii]); d=np.array([F[i]['A']-F[i]['1'] for i in ii],float)
vv=np.array([rows[i]['video'] for i in ii]); U=np.unique(vv); ix={u:np.where(vv==u)[0] for u in U}
sl=lambda k: np.polyfit(x[k],d[k],1)[0]
b=sl(np.arange(len(ii))); bb=[sl(np.concatenate([ix[u] for u in rng.choice(U,len(U))])) for _ in range(2000)]
print('A-1 slope on log(pre) among pre>=3 min (n=%d): %+.4f [%+.4f,%+.4f] per unit log'%(len(ii),b,*np.percentile(bb,[2.5,97.5])))
for lo_,hi_ in [(3,10),(10,1e9)]:
    k=[i for i in ii if lo_<=pre(i)<hi_]; print('  A-1 pre %s-%s n=%d %+.3f'%(lo_,hi_,len(k),np.mean([F[i]['A']-F[i]['1'] for i in k])))

