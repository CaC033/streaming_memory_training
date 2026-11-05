# per-second merger embeddings (r31 feat, all 103 videos): (a) count of segments similar to the answer span (A seed 0),
# (b) how typical the answer span is of its own video (B tree 6), vs being distracted under full KV. zero GPU
import os; exec(open('d1_common.py').read())
fullc={}
src=open(OB+'/analysis_ideation12/gate_ww/gate_whatwhen.py').read()
# full KV correctness: from err_rows field F (full cache, ovo-03)
pop=[]
byv=collections.defaultdict(list)
for i,r in er.items():
    q=Q[i]
    if r['stable']!=1 or r.get('EV')!=1 or r['F'] is None: continue
    a,b=q.get('ev_a'),q.get('ev_b')
    if a is None or b is None or (b-a)>=0.5*q['duration'] or (b-a)>120: continue
    byv[q['video_rel']].append(i)
P('population stable & clip-correct & span<=120s:',sum(len(x) for x in byv.values()),'videos',len(byv))
TH=[0.80,0.85,0.90]
out=[]; vrep={}
for v,ids in byv.items():
    f=OB+'/results/r31/feat/%s.npz'%v
    if not os.path.exists(f): continue
    X=np.load(f)['mean'].astype(np.float32); X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-6
    mu=X.mean(0); Xc=X-mu
    # video repetitiveness: share of variance in top-8 PCs of centred embeddings (subsample 2000 s)
    sub=Xc[rng.choice(len(Xc),min(2000,len(Xc)),replace=False)]
    s=np.linalg.svd(sub,compute_uv=False); vrep[v]=float((s[:8]**2).sum()/(s**2).sum())
    Y=Xc/(np.linalg.norm(Xc,axis=1,keepdims=True)+1e-6)   # video-centred, renormalised
    for i in ids:
        q=Q[i]; a,b=int(q['ev_a']),int(q['ev_b']); t=int(min(q['realtime'],len(X)))
        if b>=len(X): continue
        e=Xc[a:b+1].mean(0); en=np.linalg.norm(e); e=e/(en+1e-6)
        sim=Y[:t]@e
        inn=Y[a:b+1]@e; thr=float(np.median(inn))                      # lookalike = as close to the span centroid as a typical span second
        mask=np.ones(t,bool); mask[max(0,a-16):b+17]=False
        # distinctiveness: norm of centred span mean vs random spans of equal length in the same video
        L=b-a+1; starts=rng.integers(0,max(1,len(X)-L),50)
        rnd=np.median([np.linalg.norm(Xc[s0:s0+L].mean(0)) for s0 in starts])
        rec=dict(id=i,v=v,y=1-er[i]['F'],d1=int(BK[i]=='D1'),pre=a,typ=-float(en/(rnd+1e-6)))
        hit=(sim>=thr)&mask
        rec['sec']=int(hit.sum()); mins=set((np.where(hit)[0]//60).tolist())
        rec['min']=len(mins); rec['premin']=len([m for m in mins if m*60<a]); rec['minfrac']=len(mins)/max(1,t/60)
        rec['maxout']=float(sim[mask].max()) if mask.any() else np.nan
        out.append(rec)
P('questions with features',len(out),'distracted (full wrong)',sum(r['y'] for r in out),'of which D1',sum(r['d1'] for r in out))
def comp(key,sub,lab):
    U=[(r['v'],(r['y'],r[key])) for r in sub if not np.isnan(r[key])]
    est=vboot(U,lambda xs: auroc([v for g,v in xs if g==1],[v for g,v in xs if g==0]))
    P('  %-14s %-22s n=%d (y=1 %d) AUROC(distracted higher) %s | median y1 %.2f y0 %.2f'%(key,lab,len(U),sum(g for _,(g,_) in U),f1(est),np.median([v for _,(g,v) in U if g==1]),np.median([v for _,(g,v) in U if g==0])))
for key in ['min','premin','sec','minfrac','maxout','typ']:
    comp(key,out,'all')
    comp(key,[r for r in out if r['pre']>=180],'pre>=3min')
# within-video: demeaned
P('\n## within-video (video fixed effect): corr of demeaned key with demeaned outcome, video bootstrap')
def wv(key,sub):
    by=collections.defaultdict(list)
    for r in sub: by[r['v']].append(r)
    U=[]
    for v,rs in by.items():
        if len(rs)<2: continue
        ky=np.array([r[key] for r in rs],float); yy=np.array([r['y'] for r in rs],float)
        for r,k_,y_ in zip(rs,ky-ky.mean(),yy-yy.mean()): U.append((v,(k_,y_)))
    st=lambda xs: float(np.sum([a*b for a,b in xs])/np.sqrt(np.sum([a*a for a,b in xs])*np.sum([b*b for a,b in xs])+1e-12))
    P('  %-12s n=%d corr %s'%(key,len(U),f1(vboot(U,st))))
for key in ['min','premin','minfrac','maxout','typ']:
    wv(key,out); wv(key,[r for r in out if r['pre']>=180])
P('\n## saturation: median similar minutes before evidence (span-median threshold, centred) by pre-evidence length, and distraction rate')
for lo,hi in ((0,60),(60,180),(180,600),(600,1800),(1800,1e9)):
    s=[r for r in out if lo<=r['pre']<hi]
    if s: P('  pre %5d-%5s n=%3d  similar pre-minutes median %.1f mean %.1f | distracted %.3f'%(lo,str(hi),len(s),np.median([r['premin'] for r in s]),mean([r['premin'] for r in s]),mean([r['y'] for r in s])))
P('\n## video repetitiveness (top-8 PC variance share) vs per-video distraction rate')
vv=collections.defaultdict(list)
for r in out: vv[r['v']].append(r['y'])
xs=[(vrep[v],mean(y),len(y),Q[byv[v][0]]['duration']) for v,y in vv.items() if len(y)>=3]
xs=np.array(xs); P('videos',len(xs),'spearman(rep, rate) %.3f'%np.corrcoef(np.argsort(np.argsort(xs[:,0])),np.argsort(np.argsort(xs[:,1])))[0,1],
  '| spearman(duration, rate) %.3f | spearman(rep,duration) %.3f'%(np.corrcoef(np.argsort(np.argsort(xs[:,3])),np.argsort(np.argsort(xs[:,1])))[0,1],np.corrcoef(np.argsort(np.argsort(xs[:,0])),np.argsort(np.argsort(xs[:,3])))[0,1]))
# bootstrap the spearman over videos
idx=np.arange(len(xs)); bs=[]
for _ in range(2000):
    p=rng.choice(idx,len(idx)); bs.append(np.corrcoef(np.argsort(np.argsort(xs[p,0])),np.argsort(np.argsort(xs[p,1])))[0,1])
P('  spearman CI [%.3f, %.3f]'%tuple(np.percentile(bs,[2.5,97.5])))
json.dump(out,open('d1_emb_rows.json','w'))
