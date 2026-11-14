
import json,glob,os,collections,numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
nrm=lambda x: x/np.linalg.norm(x,axis=-1,keepdims=True)
QF=[x for x in json.load(open(B+'/data/vmt/qa_final.json')) if x.get('split')=='train' and x['fmt']=='mc' and len(x['options'])==4]
TX={}
def tx(stem):
    if stem not in TX:
        f=B+f'/results/r111/text/{stem}.npz'
        if not os.path.exists(f): TX[stem]=None
        else:
            z=np.load(f); TX[stem]=(dict((i,j) for j,i in enumerate(z['ids'])), np.concatenate([[0],np.cumsum(z['nopt'])]), z['tqo'].astype(np.float32))
    return TX[stem]
TI={}
def ti(stem):
    if stem not in TI:
        f=B+f'/results/r111/tiles/{stem}.npz'
        TI[stem]=None if not os.path.exists(f) else (np.load(f)['tiles'], nrm(np.load(f)['tile'].astype(np.float32)))
    return TI[stem]
items=[]
for x in QF:
    t=tx(x['stem']); g=ti(x['stem'])
    if t is None or g is None or x['id'] not in t[0]: continue
    ix,off,tqo=t; j=ix[x['id']]; O=nrm(tqo[off[j]:off[j+1]])
    T,W=g; a,b=x['ev']; h=np.where((T[:,0]<b)&(T[:,1]>a))[0]
    if len(h)==0: continue
    items.append(dict(id=x['id'],stem=x['stem'],type=x['type'],ans=O[x['gt']],O=O,opts=x['options'],gt=x['gt'],ev=W[h],W=W,lng=int(np.argmax([len(o) for o in x['options']])==x['gt']),yes=x['options'][x['gt']].strip().lower().startswith('yes')))
print('usable train mc questions with text+tiles',len(items),'of',len(QF))

import pickle
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('/data/gpfs/projects/punim2888/models/Qwen3.5-2B')
OD=B+'/analysis_ovo111/ideation19/checker2'
def fmt(opts):
    ln=np.array([len(tok(' '+o,add_special_tokens=False)['input_ids']) for o in opts],float)
    ch=np.array([len(o) for o in opts],float); lng=(ch==ch.max()).astype(float)
    yes=np.array([o.strip().lower().startswith('yes') for o in opts],float); P=np.eye(4)[:,1:]
    f=np.column_stack([ln/10,lng,yes,P]); return f-f.mean(0)
cen=lambda v: (v-v.mean())*20
rng=np.random.default_rng(1)
# plain set
Fp=[];Cp=[];Yp=[];Wp=[]
for it in items:
    Fp.append(fmt(it['opts'])); Cp.append(cen((it['ev']@it['O'].T).max(0))); Yp.append(it['gt'])
Fp,Cp,Yp=map(np.array,(Fp,Cp,Yp))
lng_ok=np.array([f[y,1]>0 for f,y in zip(Fp,Yp)]); yes_ok=np.array([f[y,2]>0 for f,y in zip(Fp,Yp)]); isyn=np.array([any(o.strip().lower().startswith(('yes','no')) for o in it['opts']) for it in items])
w=np.ones(len(Yp)); sh=lng_ok.mean(); w[lng_ok]*=0.25/sh; w[~lng_ok]*=0.75/(1-sh)
if isyn.sum(): sy=yes_ok[isyn].mean(); w[isyn&yes_ok]*=0.5/sy; w[isyn&~yes_ok]*=0.5/max(1-sy,1e-3)
w*=len(w)/w.sum()
print('plain set',len(Yp),'longest-correct share %.2f'%lng_ok.mean(),' reweighted share %.2f'%(np.sum(w*lng_ok)/w.sum()))
# rotation groups
byt={}
for i,it in enumerate(items): byt.setdefault(it['type'],{}).setdefault(it['stem'],[]).append(i)
Fr=[];Cr=[];Yr=[];ng=0
for ty,st in byt.items():
    stems=list(st)
    if len(stems)<4: continue
    for _ in range(int(len(items)*1.0/len(byt))):
        ss=rng.choice(len(stems),4,replace=False); G=[items[st[stems[s]][rng.integers(len(st[stems[s]]))]] for s in ss]
        A=np.stack([g['ans'] for g in G]); S=np.array([[(g['ev']@A[j]).max() for j in range(4)] for g in G])
        if not (all(S[k,k]>np.delete(S[k],k).max() for k in range(4)) and all(S[j,j]>np.delete(S[:,j],j).max() for j in range(4))): continue
        opts=[g['opts'][g['gt']] for g in G]; f=fmt(opts); ng+=1
        for k in range(4): Fr.append(f); Cr.append(cen(S[k])); Yr.append(k)
Fr,Cr,Yr=map(np.array,(Fr,Cr,Yr)); print('rotation groups',ng,'copies',len(Yr))
# dose set: evidence tile mixed with another training video's tile
Fd=[];Cd=[];Td=[]
for i,it in enumerate(items):
    j=rng.integers(len(items))
    while items[j]['stem']==it['stem']: j=rng.integers(len(items))
    lam=rng.choice([0,.25,.5,.75,1.]); e=lam*it['ev'][0]+(1-lam)*items[j]['ev'][0]; e=e/np.linalg.norm(e)
    Fd.append(fmt(it['opts'])); Cd.append(cen(it['O']@e)); t=np.full(4,(1-lam)/4); t[it['gt']]+=lam; Td.append(t)
Fd,Cd,Td=map(np.array,(Fd,Cd,Td))
def sm(z): z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def train(Fm,C,T,wt=None,steps=1500,lr=0.05):
    a=np.zeros(Fm.shape[2]); b=0.0; st={'a':[0,0],'b':[0,0]}; wt=np.ones(len(T)) if wt is None else wt
    for t in range(1,steps+1):
        z=np.einsum('qok,k->qo',Fm,a)+b*C; r=(sm(z)-T)*wt[:,None]/wt.sum()
        for k,g in (('a',np.einsum('qo,qok->k',r,Fm)),('b',(r*C).sum())):
            m1,v1=st[k]; m1=0.9*m1+0.1*g; v1=0.999*v1+0.001*g*g; st[k]=[m1,v1]; step=0.05*(m1/(1-0.9**t))/(np.sqrt(v1/(1-0.999**t))+1e-8)
            if k=='a': a=a-step
            else: b=b-step
    return a,b
onehot=lambda Y: np.eye(4)[Y]
F_=pickle.load(open(OD+'/feat.pkl','rb')); Lv=F_['lvb']
TE=[(np.array(d['lg']['carved_none']),fmt(d['options']),cen(np.array(d['cos_own30'])),cen(np.array(d['cos_oth_ev'])),d['gt']) for d in Lv.values() if len(d['options'])==4]
def ev(a,b):
    o=x=oz=xz=0; pl=0
    for z0,f,co,cx,gt in TE:
        fo=f@a; o+=np.argmax(fo+b*co)==gt; x+=np.argmax(fo+b*cx)==gt; oz+=np.argmax(z0+fo+b*co)==gt; xz+=np.argmax(z0+fo+b*cx)==gt; pl+=np.argmax(z0+fo+b*co)==np.argmax(f[:,1])
    return o,x,oz,xz,pl/len(TE)
for nm,args in (('plain',(Fp,Cp,onehot(Yp))),('reweighted (simplest)',(Fp,Cp,onehot(Yp),w)),('rotation groups',(Fr,Cr,onehot(Yr))),('plain + rotation',(np.concatenate([Fp,Fr]),np.concatenate([Cp,Cr]),onehot(np.concatenate([Yp,Yr])))),('dose mixing',(Fd,Cd,Td))):
    a,b=train(*args); o,x,oz,xz,pl=ev(a,b)
    print(f'{nm:24s} fmt(ntok/10,longest,yes)=[{a[0]:+.2f},{a[1]:+.2f},{a[2]:+.2f}] pos=[{a[3]:+.2f},{a[4]:+.2f},{a[5]:+.2f}] b={b:+.3f} | LVB fmt+content own {o} other {x} own-other {o-x:+d} | with no-read scores own {oz} other {xz} own-other {oz-xz:+d} picks-longest {pl:.2f}')

