
import pickle, numpy as np, json, re, collections
from transformers import AutoTokenizer
OD='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/checker2'
F=pickle.load(open(OD+'/feat.pkl','rb')); V=F['val']; L=F['lvb']
tok=AutoTokenizer.from_pretrained('/data/gpfs/projects/punim2888/models/Qwen3.5-2B')
rng=np.random.default_rng(0)
def boot(diff, cl, n=2000):
    cl=np.asarray(cl); u=np.unique(cl); idx={c:np.where(cl==c)[0] for c in u}; s=[]
    for _ in range(n):
        pick=rng.choice(u,len(u)); s.append(sum(diff[idx[c]].sum() for c in pick))
    return np.percentile(s,[2.5,97.5])
def acc(S,gt): return np.array([int(np.argmax(s)==g) for s,g in zip(S,gt)])
# ---------- validation 209 ----------
vq=list(V); gtv=[V[q]['gt'] for q in vq]; clv=[V[q]['stem'] for q in vq]
G=lambda k:[np.array(V[q]['lg'][k]) for q in vq]
N,O,X,M,Z=G('none_2048'),G('own_2048'),G('other_2048'),G('mean_2048'),G('zero_2048')
qo=acc(G('qonly'),gtv)
print('VAL n',len(vq))
base=acc(N,gtv); own=acc(O,gtv)
hard=(qo==0)&(base==0)
wemm=np.array([int(np.argmax(V[q]['cos_own_ev'])==V[q]['gt']) for q in vq])
b1=(own==0)&(wemm==1)
print('buckets: hard(qonly wrong & none wrong)',hard.sum(),' own wrong & WeMM-ev top1',b1.sum())
def row(name,S,ref=None):
    a=acc(S,gtv); d0=a-base; d1=a-own
    print(f'{name:34s} {a.sum():4d} | -none {d0.sum():+d} {boot(d0,clv).round().astype(int).tolist()} | -own {d1.sum():+d} {boot(d1,clv).round().astype(int).tolist()} | hard {a[hard].sum()} | b1 {a[b1].sum()}')
    return a
for nm,S in [('none',N),('own',O),('other',X),('mean',M),('zero',Z)]: row(nm,S)
for lam in (0.5,1,2,4):
    row(f'none+{lam}(own-other)',[n+lam*(o-x) for n,o,x in zip(N,O,X)])
    row(f'none+{lam}(own-mean)',[n+lam*(o-m) for n,o,m in zip(N,O,M)])
# content-only direction
row('argmax(own-other) only',[o-x for o,x in zip(O,X)])
row('argmax(own-mean) only',[o-m for o,m in zip(O,M)])
# agreement of content term with WeMM evidence ranking
co=np.array([int(np.argmax(np.array(o)-np.array(x))==np.argmax(V[q]['cos_own_ev'])) for o,x,q in zip(O,X,vq)])
print('val: argmax(own-other) == WeMM ev argmax',co.sum(),'/',len(vq),' (4-opt chance ~25%)')
# ---------- LVBench 314 ----------
lq=list(L); gtl=[L[q]['gt'] for q in lq]; cll=[L[q]['video'] for q in lq]
H=lambda k:[np.array(L[q]['lg'][k]) for q in lq]
Nl,Ol,Xl,Bl=H('carved_none'),H('own'),H('other'),H('base')
basel=acc(Nl,gtl); ownl=acc(Ol,gtl)
w30=np.array([int(np.argmax(L[q]['cos_own30'])==L[q]['gt']) for q in lq])
d1b=(ownl==0)&(w30==1); d2b=(basel==1)&(ownl==0)
print('LVB n',len(lq),' bucket own wrong & WeMM 30s-ev top1 (proxy for the 43):',d1b.sum(),' none right & own wrong:',d2b.sum())
def rowl(name,S):
    a=acc(S,gtl); d0=a-basel; d1=a-ownl
    print(f'{name:34s} {a.sum():4d} | -none {d0.sum():+d} {boot(d0,cll).round().astype(int).tolist()} | -own {d1.sum():+d} {boot(d1,cll).round().astype(int).tolist()} | d1proxy {a[d1b].sum()} | d2 {a[d2b].sum()}')
for nm,S in [('carved_none',Nl),('base',Bl),('own',Ol),('other',Xl)]: rowl(nm,S)
for lam in (0.5,1,2,4): rowl(f'none+{lam}(own-other)',[n+lam*(o-x) for n,o,x in zip(Nl,Ol,Xl)])
rowl('argmax(own-other) only',[o-x for o,x in zip(Ol,Xl)])
co=np.array([int(np.argmax(o-x)==np.argmax(L[q]['cos_own30'])) for o,x,q in zip(Ol,Xl,lq)])
print('lvb: argmax(own-other) == WeMM 30s-ev argmax',co.sum(),'/',len(lq))
# ---------- per-option regression (within-question centred) ----------
def feats(d, opts, z0):
    n=len(opts); ln=np.array([len(tok(' '+o,add_special_tokens=False)['input_ids']) for o in opts],float)
    ch=np.array([len(o) for o in opts],float)
    lng=(ch==ch.max()).astype(float); yes=np.array([o.strip().lower().startswith('yes') for o in opts],float)
    pos=np.arange(n,dtype=float)
    return ln,lng,yes,pos
def reg(name, Dl, keys):
    Y=[];Xf=[]
    for dlt,f in Dl:
        Y.append(dlt-dlt.mean()); Xf.append(np.stack([v-v.mean() for v in f],1))
    Y=np.concatenate(Y); Xf=np.concatenate(Xf)
    def r2(cols):
        A=Xf[:,cols]; beta,*_=np.linalg.lstsq(A,Y,rcond=None); res=Y-A@beta; return 1-res.var()/Y.var(), beta
    full,beta=r2(list(range(len(keys))))
    out=f'{name}: R2 all={full:.3f} coefs '+' '.join(f'{k}={b:+.3f}' for k,b in zip(keys,beta))
    for i,k in enumerate(keys):
        rr,_=r2([j for j in range(len(keys)) if j!=i]); out+=f' | dR2[{k}]={full-rr:.3f}'
    print(out)
keys=['ntok','longest','yes','pos','z0','wemm_ev']
for setn,src,pairs in (('VAL',V,[('own_2048','none_2048'),('other_2048','none_2048'),('mean_2048','none_2048')]),('LVB',L,[('own','carved_none'),('other','carved_none')])):
    for a_,b_ in pairs:
        Dl=[]
        for q,d in src.items():
            if len(d['options'])!=4: continue
            z0=np.array(d['lg'][b_]); dlt=np.array(d['lg'][a_])-z0
            ln,lng,yes,pos=feats(d,d['options'],z0)
            Dl.append((dlt,[ln,lng,yes,pos,z0,np.array(d['cos_own_ev'] if setn=='VAL' else d['cos_own30'])]))
        reg(f'{setn} {a_}-{b_} (n={len(Dl)})',Dl,keys)
# ---------- position effect from option rotations (val, ovo-112) ----------
for cond in ('own','other','mean'):
    P=np.zeros(4); C=np.zeros(4); LN=[];DD=[]
    for q,d in V.items():
        if len(d['options'])!=4 or 'lg112' not in d: continue
        lg=d['lg112']; dsum=np.zeros(4)
        for k in range(4):
            tag='' if k==0 else f'@o{k}'
            a=np.array(lg[f'{cond}{tag}_2048']); b=np.array(lg[f'none{tag}_2048']); dl=a-b; dl=dl-dl.mean()
            # position p holds original option (p+k)%4
            for p in range(4): P[p]+=dl[p]; C[p]+=1; dsum[(p+k)%4]+=dl[p]
        LN.append(np.array([len(tok(' '+o,add_special_tokens=False)['input_ids']) for o in d['options']],float)); DD.append(dsum/4)
    LN=np.concatenate([x-x.mean() for x in LN]); DD=np.concatenate(DD)
    print(f'VAL rotation {cond}-none: mean delta by letter position A..D',(P/C).round(3).tolist(),' corr(option-avg delta, ntok)=%.3f'%np.corrcoef(LN,DD)[0,1], ' slope per token=%.4f'%(np.dot(LN,DD)/np.dot(LN,LN)))

