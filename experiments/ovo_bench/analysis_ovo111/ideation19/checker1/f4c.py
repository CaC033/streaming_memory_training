
exec(open('f4.py').read().split("TAUS=")[0])
TAUS=[0.05,0.1,0.2,0.5]; BETAS=[0,5]; LAMC=[1,2,4,8,16]; LAMS=[1,2,5,10,20,50,100,200]
LV=np.array([LVB['q'][q]['video'] for q in LQ]); vids=sorted(set(LV)); none_l=acc('lvb',{q:0 for q in LQ},0)
def lovo(kind):
    tot=np.zeros(len(LQ),int)
    grid=[(t,b,l) for t in TAUS for b in BETAS for l in LAMC] if kind=='card' else [(d,l) for d in (False,True) for l in LAMS]
    A={}
    for g in grid:
        F=feats('lvb','own',False,'card',tau=g[0],beta=g[1]) if kind=='card' else feats('lvb','own',False,'simple',demean=g[0])
        A[g]=acc('lvb',F,g[-1])
    for v in vids:
        tr=LV!=v; g=max(grid,key=lambda g:A[g][tr].sum()); tot[LV==v]=A[g][LV==v]
    best=max(grid,key=lambda g:A[g].sum()); return tot,best,A[best].sum()
lc,bc,bca=lovo('card'); ls,bs,bsa=lovo('simple')
k43=[LQ.index(q) for q in KEY43]
print(f"LOVO LVB 30s (wide grid): card {lc.sum()} simple {ls.sum()} none {none_l.sum()} card-simple {fmt(boot(lc-ls,LV))} card-none {fmt(boot(lc-none_l,LV))} simple-none {fmt(boot(ls-none_l,LV))}")
print(f"KEY43 LOVO: card {lc[k43].sum()} simple {ls[k43].sum()} none {none_l[k43].sum()}")
print('in-sample best on LVB (optimistic): card',bc,bca,' simple',bs,bsa)

