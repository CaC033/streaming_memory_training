
import pickle, numpy as np, json
from p1 import val_recs, lv_recs, VAL, LV, nrm, by_prop, zc, lvgroups, P
rng=np.random.default_rng(1); NB=2000
TAU=[0.005,0.01,0.02,0.05]; GAM=[1,4]; BETA=np.round(np.arange(0,6.01,0.1),2)
def vote(C,tau,gam):
    Z=C/tau; Z=Z-Z.max(1,keepdims=True); p=np.exp(Z); p/=p.sum(1,keepdims=True); n=C.shape[1]
    H=-(p*np.log(p+1e-12)).sum(1)/np.log(n); w=(1-H)**gam; return (w[:,None]*p).sum(0)/max(w.sum(),1e-12)
def segsets(R,kind,mode,seed=None):
    """return list of C matrices (segments x options) per question"""
    out=[]; r2=np.random.default_rng(seed)
    if kind=='val':
        streams=list(VAL['W'])
        for r in R:
            q=r['q']; t=q['stream']; O=nrm(q['O'])
            if seed is None: W=VAL['W'][t]
            else:
                cand=[s for s in streams if s!=t and s!=VAL['partner'].get(t,'') ]; u=cand[r2.integers(len(cand))]; W=by_prop(VAL['W'][u],len(VAL['W'][t]))
            C=nrm(W)@O.T; out.append(C[q['ev']] if mode=='ev' else C)
    else:
        vids=list(LV['W'])
        for r in R:
            q=r['q']; v=q['video']; O=nrm(q['O']); n=len(LV['W'][v])
            if seed is None: G=lvgroups(v)
            else:
                cand=[x for x in vids if x!=v]; u=cand[r2.integers(len(cand))]; G=lvgroups(v,LV['W'][u][np.arange(n)%len(LV['W'][u])])
            C=G@O.T; out.append(C[q['hit']] if mode=='ev' else C)
    return out
def correct_tensor(R,Cs):
    # returns array [tau,gam,beta,q] correct
    M=np.zeros((len(TAU),len(GAM),len(BETA),len(R)),np.int8)
    for a,tau in enumerate(TAU):
        for b,gam in enumerate(GAM):
            V=[zc(vote(C,tau,gam)) for C in Cs]; s=np.sqrt(np.mean(np.concatenate(V)**2))+1e-12
            for j,(r,v) in enumerate(zip(R,V)):
                sc=r['lg']['none'][None,:]+BETA[:,None]*(v/s)[None,:]; M[a,b,:,j]=np.argmax(sc,1)==r['gt']
    return M
def lovo(R,M):
    cl=np.array([r['cl'] for r in R]); pred=np.zeros(len(R)); picks=[]
    tot=M.sum(-1)
    for c in np.unique(cl):
        te=cl==c; s=tot-M[...,te].sum(-1); i=np.unravel_index(np.argmax(s),s.shape); picks.append((TAU[i[0]],GAM[i[1]],BETA[i[2]])); pred[te]=M[i[0],i[1],i[2],te]
    return pred,picks
def cb(v,cl):
    ucl=np.unique(cl); s=np.array([v[cl==c].sum() for c in ucl]); idx=rng.integers(0,len(ucl),(NB,len(ucl))); b=s[idx].sum(1); return f'{v.sum():+.1f} [{np.percentile(b,2.5):+.1f},{np.percentile(b,97.5):+.1f}]'
import collections
for name,kind,R in (('验证 2K 保留（不读 = ovo-112 none_2048）','val',val_recs('2048','')),('验证 8K 保留','val',val_recs('8192','')),('LVBench 314（不读 = carved_none，51 合并组）','lv',lv_recs())):
    cl=np.array([r['cl'] for r in R]); base=np.array([int(np.argmax(r['lg']['none'])==r['gt']) for r in R],float); own=np.array([int(np.argmax(r['lg']['own'])==r['gt']) for r in R],float)
    P(f'\n#### {name}：{len(R)} 题，不读 {int(base.sum())}，读本视频段摘要 {int(own.sum())}')
    P('| 版本 | 答对 | 比不读多 [按视频自助 95%] | 比别的视频对照多 [95%] | 留一视频选出的参数（最常见） |'); P('|---|---|---|---|---|')
    for mode in ('all','ev'):
        po,pk=lovo(R,correct_tensor(R,segsets(R,kind,mode)))
        ctr=[]; 
        for sd in range(5): pc,_=lovo(R,correct_tensor(R,segsets(R,kind,mode,seed=100+sd))); ctr.append(pc)
        ctr=np.mean(ctr,0)
        lab={'all':'F4 所有段参与（位置未知）','ev':'上界参照：只用已知证据段'}[mode]
        P(f'| {lab} | {po.sum():.0f} | {cb(po-base,cl)} | {cb(po-ctr,cl)} | {collections.Counter(pk).most_common(1)[0]} |')
        P(f'| {lab} 的对照：别的视频的段（5 次随机配对平均） | {ctr.sum():.1f} | {cb(ctr-base,cl)} | — | — |')
        if mode=='all':
            hard=(base==0)
            P(f'  - 不读答错的 {int(hard.sum())} 题中 F4 改对 {int(po[hard].sum())}，对照平均改对 {ctr[hard].sum():.1f}；不读答对的 {int((~hard).sum())} 题中 F4 改错 {int((1-po[~hard]).sum())}，对照平均改错 {(1-ctr[~hard]).sum():.1f}')

