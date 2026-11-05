# Run-17 premise check P1 (theory card): does the number of near-copies of the evidence content
# elsewhere in the video separate lost (store A wrong, full right) from right questions?
import json, numpy as np, pandas as pd, sys
FEAT='results/r31/feat/'
g=pd.read_csv('analysis_ideation17/grp17.csv')
rows=[json.loads(l) for l in open('data/lvb_full_stream.jsonl')]
q={r['id']:r for r in rows}
rng=np.random.default_rng(17)
out=[]
for vid,gv in g.groupby('video'):
    d=np.load(FEAT+vid+'.npz'); X=d['mean'].astype(np.float32)
    X-=X.mean(0,keepdims=True); X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-6
    N=len(X); S=X@X.T
    # per-video threshold: 99th pct of pair sims with separation > 30 s
    i=rng.integers(0,N,200000); j=rng.integers(0,N,200000); ok=np.abs(i-j)>30
    thr=np.quantile(S[i[ok],j[ok]],0.99)
    # per-second copy count (outside +-30 s) for within-video percentile
    idx=np.arange(N)
    far=np.abs(idx[:,None]-idx[None,:])>30
    kall=((S>thr)&far).sum(1)
    for _,x in gv.iterrows():
        r=q[x['id']]; a=r['ev_a']; b=r['ev_b']
        if a is None or b is None: continue
        lo=int(np.floor(min(a,b))); hi=max(lo,int(np.ceil(max(a,b)))-1); hi=min(hi,N-1); lo=min(lo,N-1)
        E=np.arange(lo,hi+1)
        mask=np.ones(N,bool); mask[max(0,lo-30):min(N,hi+31)]=False
        k=((S[E][:,mask])>thr).sum(1)
        mx=S[E][:,mask].max(1) if mask.any() else np.zeros(len(E))
        pct=np.mean(kall[E][:,None]>=kall[None,:],axis=1) if False else np.array([np.mean(kall<=kk) for kk in k])
        out.append(dict(id=x['id'],video=vid,grp=x['grp'],task=x['task'],span=hi-lo+1,relpos=lo/N,dur=N,
            logk_mean=float(np.mean(np.log1p(k))),k_med=float(np.median(k)),k_min=float(k.min()),k_max=float(k.max()),
            maxsim_mean=float(mx.mean()),pct_mean=float(pct.mean())))
    print(vid,N,round(float(thr),3),flush=True)
pd.DataFrame(out).to_csv('analysis_ideation17/copycount17_centred.csv',index=False)
print('done',len(out))
