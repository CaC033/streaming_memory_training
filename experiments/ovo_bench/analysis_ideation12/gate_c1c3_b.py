
import json, glob, collections, numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
rng=np.random.default_rng(1)
rows={r['id']:r for r in json.load(open(E+'/ovo_bench/analysis_ideation12/err_rows.json'))}
Q={}
for l in open(E+'/ovo_bench/data/lvb_full_stream.jsonl'):
    d=json.loads(l); Q[d['id']]=d
pops=json.load(open(E+'/ovo_bench/analysis_ideation12/gate_c1c3_pops.json'))
F={}
for f in sorted(glob.glob(E+'/memory_splice/results/lvb_fact/p*.jsonl')):
    for l in open(f):
        x=json.loads(l)
        if x.get('kind') not in (None,'q'): continue
        gt='ABCDEFGH'.index(x['answer'])
        F[int(x['uid'])]={k.split(' ')[0]:int(np.argmax(v)==gt) for k,v in x['res'].items()}
bins=[(0,1),(1,3),(3,10),(10,30),(30,60),(60,1e9)]
print('== ms-42 accuracy of every cell by minutes before evidence (questions in lvb_fact)')
for name in ['all974','D1(121 bucket)']:
    for lo,hi in bins:
        ii=[int(i) for i in pops[name] if lo*60<=Q[int(i)]['ev_a']<hi*60]
        if not ii: continue
        a={c:np.mean([F[i][c] for i in ii]) for c in ['1','A','C','3']}
        print(f"  {name:15s} {lo:>2}-{hi if hi<1e8 else 'inf'} n={len(ii):3d} "+' '.join(f'{c}={v:.3f}' for c,v in a.items())+f"  A-1={a['A']-a['1']:+.3f} 3-A={a['3']-a['A']:+.3f}")
# ---------- full set (EV available): interference = F==0 among EV==1
P=[r for r in rows.values() if r['EV']==1 and r['F'] is not None]
print('\n== population EV==1 (evidence-only right):',len(P),'videos',len({r['video'] for r in P}))
def pre(r): return Q[r['id']]['ev_a']
def post(r): return Q[r['id']]['realtime']-Q[r['id']]['ev_b']
y=np.array([1-r['F'] for r in P]); pr=np.array([pre(r) for r in P])/60; po=np.array([post(r) for r in P])/60
du=np.array([r['dur'] for r in P])/60; sp=np.array([r['span'] for r in P])/60; vid=np.array([r['video'] for r in P])
tasks=sorted({r['task'] for r in P}); tk=np.array([[r['task']==t for t in tasks[1:]] for r in P],float)
print('interference rate by pre bins / age(post) bins / pre<3 x post tertile')
for lab,arr in [('pre',pr),('post(age)',po)]:
    for lo,hi in bins:
        m=(arr>=lo)&(arr<hi); 
        if m.sum(): print(f'  {lab:9s} {lo:>2}-{hi if hi<1e8 else "inf"} min n={m.sum():4d} rate={y[m].mean():.3f}')
qt=np.quantile(po,[1/3,2/3])
for k,(a,b) in enumerate([(0,qt[0]),(qt[0],qt[1]),(qt[1],1e9)]):
    m=(po>=a)&(po<b)
    print(f'  post tertile {k} ({a:.0f}-{b if b<1e8 else 999:.0f} min): pre<3 n={(m&(pr<3)).sum()} rate={y[m&(pr<3)].mean() if (m&(pr<3)).sum() else float("nan"):.3f} | pre>=3 n={(m&(pr>=3)).sum()} rate={y[m&(pr>=3)].mean():.3f}')
# D1 section-0.5 metric reproduction: span<=120 s, EV-F net by age bins, on 1114
Pall=[r for r in rows.values() if r['EV'] is not None and r['F'] is not None and r['span'] is not None and r['span']<=120]
print('\nD1-style (span<=120 s, all 1114 with EV): n=',len(Pall))
for lab,fn in [('age',post),('pre',pre)]:
    for lo,hi in [(0,10),(10,30),(30,60),(60,1e9)]:
        s=[r for r in Pall if lo*60<=fn(r)<hi*60]
        if s: print(f'  by {lab} {lo}-{hi if hi<1e8 else "inf"} n={len(s):4d} EV-F={np.mean([r["EV"]-r["F"] for r in s])*100:+.1f}  share(EV1&F0)={np.mean([r["EV"]==1 and r["F"]==0 for r in s]):.3f}  interference|EV1={np.mean([1-r["F"] for r in s if r["EV"]==1]):.3f}')
# ---------- logistic regression, video-cluster bootstrap
def logit(X,y,it=50):
    b=np.zeros(X.shape[1])
    for _ in range(it):
        p=1/(1+np.exp(-X@b)); W=p*(1-p)+1e-9
        H=X.T@(X*W[:,None])+1e-6*np.eye(X.shape[1]); b=b+np.linalg.solve(H,X.T@(y-p))
    return b
V=np.unique(vid); idx={v:np.where(vid==v)[0] for v in V}
def fit_boot(X,names,B=400,sub=None):
    m=np.ones(len(y),bool) if sub is None else sub
    b0=logit(X[m],y[m]); bs=[]
    vv=np.unique(vid[m])
    for _ in range(B):
        s=rng.choice(vv,len(vv)); ii=np.concatenate([idx[v][m[idx[v]]] for v in s])
        bs.append(logit(X[ii],y[ii]))
    bs=np.array(bs)
    for j,n in enumerate(names):
        lo,hi=np.percentile(bs[:,j],[2.5,97.5]); print(f'    {n:22s} {b0[j]:+.3f} [{lo:+.3f},{hi:+.3f}]')
one=np.ones(len(y))
ctrl=np.column_stack([np.log(du),np.log1p(sp)]+[tk[:,j] for j in range(tk.shape[1])])
cn=['log dur','log1p span']+['task:'+t[:12] for t in tasks[1:]]
print('\nM1 step: pre<3min indicator + log1p(post) + controls')
fit_boot(np.column_stack([one,(pr<3).astype(float),np.log1p(po),ctrl]),['const','pre<3min','log1p post']+cn)
print('M2 saturation, only pre>=3 min: log(pre) + log1p(post) + controls')
fit_boot(np.column_stack([one,np.log(np.maximum(pr,1e-3)),np.log1p(po),ctrl]),['const','log pre','log1p post']+cn,sub=pr>=3)
print('M3 spline in pre (knot 3 min, minutes) + controls (no post: pre+post+span=dur)')
fit_boot(np.column_stack([one,np.minimum(pr,3),np.log1p(np.maximum(pr-3,0)),ctrl]),['const','slope pre<=3 (/min)','log1p(pre-3) beyond']+cn)
# ---------- within-video linear probability (video fixed effects)
def fe(arrs):
    out=[]
    for a in arrs:
        a=a.astype(float).copy()
        for v in V: a[idx[v]]-=a[idx[v]].mean()
        out.append(a)
    return out
def lpm_fe(xs,names,B=400):
    Xd=np.column_stack(fe(xs)); yd=fe([y])[0]
    b0=np.linalg.lstsq(Xd,yd,rcond=None)[0]; bs=[]
    for _ in range(B):
        s=rng.choice(V,len(V)); 
        # re-demean within resampled clusters (same demeaned values per cluster)
        ii=np.concatenate([idx[v] for v in s]); bs.append(np.linalg.lstsq(Xd[ii],yd[ii],rcond=None)[0])
    bs=np.array(bs)
    for j,n in enumerate(names):
        lo,hi=np.percentile(bs[:,j],[2.5,97.5]); print(f'    {n:22s} {b0[j]:+.3f} [{lo:+.3f},{hi:+.3f}]')
nmulti=sum(1 for v in V if (pr[idx[v]]<3).any() and (pr[idx[v]]>=3).any())
print(f'\nM4 within-video LPM (video fixed effects; {nmulti} videos have both pre<3 and pre>=3 questions): pre<3 + log1p span + task')
lpm_fe([(pr<3).astype(float),np.log1p(sp)]+[tk[:,j] for j in range(tk.shape[1])],['pre<3min','log1p span']+['task:'+t[:12] for t in tasks[1:]])
print('M5 within-video LPM, only pre>=3: log(pre) (within a video, more pre = less post)')
m=pr>=3
Vs=np.unique(vid[m]); 
yy=y[m]; xx=np.log(pr[m]); vv=vid[m]; xs=[xx,np.log1p(sp[m])]
Xd=[];
for a in [xx,np.log1p(sp[m]),yy]:
    a=a.copy()
    for v in Vs: k=vv==v; a[k]-=a[k].mean()
    Xd.append(a)
b=np.linalg.lstsq(np.column_stack(Xd[:2]),Xd[2],rcond=None)[0]
bs=[]
for _ in range(400):
    s=rng.choice(Vs,len(Vs)); ii=np.concatenate([np.where(vv==v)[0] for v in s])
    bs.append(np.linalg.lstsq(np.column_stack(Xd[:2])[ii],Xd[2][ii],rcond=None)[0][0])
print(f'    log pre (within video, pre>=3) {b[0]:+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]')
# question-population check: are early questions easier anyway? evidence-only acc & question-only acc by pre
Pq=[r for r in rows.values() if r['EV'] is not None]
for lo,hi in [(0,3),(3,1e9)]:
    s=[r for r in Pq if lo*60<=pre(r)<hi*60]
    print(f'  pre {lo}-{hi if hi<1e8 else "inf"} min n={len(s)} EV acc={np.mean([r["EV"] for r in s]):.3f} QO acc={np.mean([r["QO"] for r in s]):.3f} full acc={np.mean([r["F"] for r in s if r["F"] is not None]):.3f} tasks={collections.Counter(r["task"] for r in s).most_common(3)}')

