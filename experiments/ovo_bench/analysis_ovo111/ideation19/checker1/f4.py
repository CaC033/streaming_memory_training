
from cm import *
import itertools, time
def lsm(x): x=np.asarray(x,float); m=x.max(); return x-m-np.log(np.exp(x-m).sum())
def segs(set_, q, which='own', merged=False):
    if set_=='lvb':
        d=LVB['q'][q]; v=LVB['videos'][d['video']]; W=v['Wo' if which=='own' else 'Wx'].astype(np.float32)
        if merged: W=np.stack([W[a:b+1].mean(0) for a,b in zip(v['gf'],v['gl'])])
    else:
        d=VAL['q'][q]; st=VAL['streams'][d['stream']]; W=st['Wo' if which=='own' else 'Wx'].astype(np.float32)
    return W
def base(set_,q): return lsm(LVB['q'][q]['lg']['carved_none']) if set_=='lvb' else lsm(VAL['q'][q]['lgv']['none_2048'])
def gt(set_,q): return (LVB if set_=='lvb' else VAL)['q'][q]['gt']
def card(W,O,tau,beta,demean=True):
    On=nrm(O); Ot=On-On.mean(0); S=W-W.mean(0) if demean else W
    a=(nrm(S)@nrm(Ot).T)/tau; a=a-a.max(1,keepdims=True); p=np.exp(a); p/=p.sum(1,keepdims=True)
    H=-(p*np.log(p+1e-12)).sum(1)/np.log(len(O)); lw=beta*(1-H); w=np.exp(lw-lw.max()); w/=w.sum()
    E=(w[:,None]*p).sum(0); return np.log(len(O)*E+1e-12)
def simple(W,O,demean=False):
    On=nrm(O); S=W-W.mean(0) if demean else W
    z=(nrm(S)@On.T).max(0); return z-z.mean()
CACHE={}
def feats(set_,which,merged,kind,**kw):
    key=(set_,which,merged,kind,tuple(sorted(kw.items())))
    if key not in CACHE:
        Q=LQ if set_=='lvb' else VQ; out={}
        for q in Q:
            d=(LVB if set_=='lvb' else VAL)['q'][q]; W=segs(set_,q,which,merged)
            out[q]=card(W,d['O'],**kw) if kind=='card' else simple(W,d['O'],**kw)
        CACHE[key]=out
    return CACHE[key]
def acc(set_,F,lam,Q=None):
    Q=Q or (LQ if set_=='lvb' else VQ)
    return np.array([right(base(set_,q)+lam*F[q],gt(set_,q)) for q in Q])
TAUS=[0.005,0.01,0.02,0.05]; BETAS=[0,2,5,10,20]; LAMC=[0.25,0.5,1,2,4]; LAMS=[1,2,5,10,20,50,100]
res=[]
t0=time.time()
best={}
# card grid on val
bc=None
for tau in TAUS:
    for beta in BETAS:
        F=feats('val','own',False,'card',tau=tau,beta=beta)
        for lam in LAMC:
            a=acc('val',F,lam).sum()
            if bc is None or a>bc[0]: bc=(a,tau,beta,lam)
bs=None
for dm in (False,True):
    F=feats('val','own',False,'simple',demean=dm)
    for lam in LAMS:
        a=acc('val',F,lam).sum()
        if bs is None or a>bs[0]: bs=(a,dm,lam)
print('val none',acc('val',{q:0 for q in VQ},0).sum(),'val own read',sum(right(VAL['q'][q]['lgv']['own_2048'],VAL['q'][q]['gt']) for q in VQ))
print('VAL-selected card (acc,tau,beta,lam)',bc,' simple (acc,demean,lam)',bs, 'time',round(time.time()-t0,1))
_,tau,beta,lamc=bc; _,dm,lams=bs
LV=np.array([LVB['q'][q]['video'] for q in LQ])
none_l=acc('lvb',{q:0 for q in LQ},0)
rows=[]
for merged in (False,True):
    for which in ('own','other'):
        Fc=feats('lvb',which,merged,'card',tau=tau,beta=beta); Fs=feats('lvb',which,merged,'simple',demean=dm)
        ac=acc('lvb',Fc,lamc); as_=acc('lvb',Fs,lams)
        rows.append((merged,which,ac,as_))
        print(f"LVB merged51={merged} segs={which}: card {ac.sum()} simple {as_.sum()} none {none_l.sum()} | card-none {fmt(boot(ac-none_l,LV))} simple-none {fmt(boot(as_-none_l,LV))} card-simple {fmt(boot(ac-as_,LV))}")
        k43=[LQ.index(q) for q in KEY43]; k54=[LQ.index(q) for q in LVBNOREAD54]
        print(f"   KEY43: card {ac[k43].sum()} simple {as_[k43].sum()} none {none_l[k43].sum()} ; noread-right/own-wrong 54: card {ac[k54].sum()} simple {as_[k54].sum()}")
# own minus other
for i,(merged,which,ac,as_) in enumerate(rows):
    if which=='own':
        aco,aso=rows[i+1][2],rows[i+1][3]
        print(f"own-other merged={merged}: card {fmt(boot(ac-aco,LV))} simple {fmt(boot(as_-aso,LV))}")
# LOVO CV on LVB (params chosen on 19 other videos) for both, 30s segments own
vids=sorted(set(LV))
def lovo(kind):
    tot=np.zeros(len(LQ),int)
    grid=[(t,b,l) for t in TAUS for b in BETAS for l in LAMC] if kind=='card' else [(d,l) for d in (False,True) for l in LAMS]
    A={}
    for g in grid:
        F=feats('lvb','own',False,'card',tau=g[0],beta=g[1]) if kind=='card' else feats('lvb','own',False,'simple',demean=g[0])
        A[g]=acc('lvb',F,g[-1])
    for v in vids:
        tr=LV!=v; g=max(grid,key=lambda g:A[g][tr].sum()); tot[LV==v]=A[g][LV==v]
    return tot
lc=lovo('card'); ls=lovo('simple')
print(f"LOVO LVB 30s: card {lc.sum()} simple {ls.sum()} none {none_l.sum()} card-simple {fmt(boot(lc-ls,LV))} card-none {fmt(boot(lc-none_l,LV))}")
# shuffle invariance check for card: permute segments
q=LQ[0]; d=LVB['q'][q]; W=segs('lvb',q); P=np.random.default_rng(0).permutation(len(W))
print('shuffle max abs diff', np.abs(card(W,d['O'],tau,beta)-card(W[P],d['O'],tau,beta)).max())
# how often card weighting is non-trivial: correlation between card feature and simple feature
cc=[np.corrcoef(feats('lvb','own',False,'card',tau=tau,beta=beta)[q], feats('lvb','own',False,'simple',demean=dm)[q])[0,1] for q in LQ]
print('per-question corr card vs simple feature: median',round(float(np.nanmedian(cc)),3),' argmax agreement',np.mean([np.argmax(feats('lvb','own',False,'card',tau=tau,beta=beta)[q])==np.argmax(feats('lvb','own',False,'simple',demean=dm)[q]) for q in LQ]).round(3))
print('time',round(time.time()-t0,1))

