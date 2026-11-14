
import pickle, numpy as np
from transformers import AutoTokenizer
OD='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/checker2'
F=pickle.load(open(OD+'/feat.pkl','rb')); V=F['val']; L=F['lvb']
tok=AutoTokenizer.from_pretrained('/data/gpfs/projects/punim2888/models/Qwen3.5-2B')
def fmt(opts):
    ln=np.array([len(tok(' '+o,add_special_tokens=False)['input_ids']) for o in opts],float)
    ch=np.array([len(o) for o in opts],float); lng=(ch==ch.max()).astype(float)
    yes=np.array([o.strip().lower().startswith('yes') for o in opts],float)
    P=np.eye(4)[:,1:]
    f=np.column_stack([ln/10,lng,yes,P]); return f-f.mean(0)
def cen(v): v=np.array(v,float); return v-v.mean()
def build(src,isval):
    Z0=[];Fm=[];Co=[];Cx=[];Cm=[];Y=[]
    for q,d in src.items():
        if len(d['options'])!=4: continue
        Z0.append(np.array(d['lg']['none_2048' if isval else 'carved_none'])); Fm.append(fmt(d['options']))
        Co.append(cen(d['cos_own_ev'] if isval else d['cos_own30'])*20); Cx.append(cen(d['cos_oth_ev'])*20); Cm.append(cen(d['cos_mean'])*20 if isval else np.zeros(4)); Y.append(d['gt'])
    return [np.array(x) for x in (Z0,Fm,Co,Cx,Cm,Y)]
TR=build(V,True); TE=build(L,False)
print('train',len(TR[5]),'test',len(TE[5]),' longest-correct share train %.2f test %.2f'%(np.mean([f[y,1]>0 for f,y in zip(TR[1],TR[5])]),np.mean([f[y,1]>0 for f,y in zip(TE[1],TE[5])])))
def sm(z): z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def grads(z,Fm,C,Y,a,b):
    p=sm(z); r=p.copy(); r[np.arange(len(Y)),Y]-=1; r/=len(Y)
    ga=np.einsum('qo,qok->k',r,Fm); gb=(r*C).sum(); return ga,gb
def loss(z,Y): p=sm(z); return -np.log(p[np.arange(len(Y)),Y]+1e-12).mean()
def train(rule,steps,lr=0.05,lam=1.0,m=0.5,opt='adam',wfix=None):
    Z0,Fm,Co,Cx,Cm,Y=TR; a=np.zeros(Fm.shape[2]); b=0.0; w=np.zeros(Fm.shape[2])
    st={}; 
    for k in ('a','b','w'): st[k]=[0,0]
    def adam(k,x,g,t):
        if opt=='sgd': return x-lr*g
        m1,v1=st[k]; m1=0.9*m1+0.1*g; v1=0.999*v1+0.001*g*g; st[k]=[m1,v1]
        return x-lr*(m1/(1-0.9**t))/(np.sqrt(v1/(1-0.999**t))+1e-8)
    for t in range(1,steps+1):
        do=np.einsum('qok,k->qo',Fm,a)+b*Co; dx=np.einsum('qok,k->qo',Fm,a)+b*Cx; dm=np.einsum('qok,k->qo',Fm,a)+b*Cm
        if rule=='plain': ga,gb=grads(Z0+do,Fm,Co,Y,a,b)
        elif rule=='poe_full': ga,gb=grads(Z0+do+(Z0+dx),Fm,Co,Y,a,b)
        elif rule=='poe_incr': ga,gb=grads(Z0+do+dx,Fm,Co,Y,a,b)
        elif rule in ('fmt_expert','fmt_expert_hinge'):
            fw=np.einsum('qok,k->qo',Fm,w); ga,gb=grads(Z0+do+fw,Fm,Co,Y,a,b); gw,_=grads(Z0+do+fw,Fm,Co,Y,a,b)
            if rule=='fmt_expert_hinge':
                lo=np.log(sm(Z0+do)[np.arange(len(Y)),Y]); lx=np.log(sm(Z0+dx)[np.arange(len(Y)),Y]); act=(lx-lo+m>0).astype(float)/len(Y)
                po=sm(Z0+do); px=sm(Z0+dx); ro=po.copy(); ro[np.arange(len(Y)),Y]-=1; rx=px.copy(); rx[np.arange(len(Y)),Y]-=1
                ga=ga+np.einsum('q,qo,qok->k',act,ro,Fm)-np.einsum('q,qo,qok->k',act,rx,Fm); gb=gb+(act[:,None]*ro*Co).sum()-(act[:,None]*rx*Cx).sum()
            w=adam('w',w,gw,t)
        elif rule=='grad_proj':
            ga,gb=grads(Z0+do,Fm,Co,Y,a,b); ha,hb=grads(Z0+dx,Fm,Cx,Y,a,b)
            g=np.r_[ga,gb]; h=np.r_[ha,hb]; g=g-(g@h)/(h@h+1e-12)*h; ga,gb=g[:-1],g[-1]
        elif rule=='poe_frozen':
            fw=np.einsum('qok,k->qo',Fm,wfix); ga,gb=grads(Z0+do+fw,Fm,Co,Y,a,b)
        elif rule=='zero_inject':
            ga,gb=grads(Z0+do,Fm,Co,Y,a,b)
            for C_,d_ in ((Cx,dx),(Cm,dm)):
                ga=ga+lam*2*np.einsum('qo,qok->k',d_,Fm)/len(Y); gb=gb+lam*2*(d_*C_).sum()/len(Y)
        a=adam('a',a,ga,t); b=adam('b',b,gb,t)
    return a,b,w
def evaluate(a,b):
    Z0,Fm,Co,Cx,Cm,Y=TE
    fo=np.einsum('qok,k->qo',Fm,a)
    acc=lambda z: int((z.argmax(1)==Y).sum())
    lng=np.array([f[:,1].argmax() for f in Fm]); 
    return acc(Z0),acc(Z0+fo+b*Co),acc(Z0+fo+b*Cx),acc(Z0+fo),acc(Z0+b*Co), float(np.mean((Z0+fo+b*Co).argmax(1)==lng))

# classic PoE: format-only bias model fitted first on z0 + w.f, then frozen
wf,_,_=train('plain',3000); wf=wf.copy()
Z0,Fm,Co,Cx,Cm,Y=TR
def fitfmt():
    a=np.zeros(Fm.shape[2]); st=[0,0]
    for t in range(1,3001):
        ga,_=grads(Z0+np.einsum('qok,k->qo',Fm,a),Fm,Co,Y,a,0); m1,v1=st; m1=0.9*m1+0.1*ga; v1=0.999*v1+0.001*ga*ga; st=[m1,v1]; a=a-0.05*(m1/(1-0.9**t))/(np.sqrt(v1/(1-0.999**t))+1e-8)
    return a
wfix=fitfmt(); print('frozen format model w=',wfix.round(2).tolist())
for steps in (150,3000):
    runs=[('plain','sgd',{}),('grad_proj','sgd',{}),('plain','adam',{}),('grad_proj','adam',{}),('zero_inject','adam',{'lam':0.1}),('zero_inject','adam',{'lam':0.01}),('poe_frozen','adam',{'wfix':wfix})]
    for rule,opt,kw in runs:
        a,b,w=train(rule,steps,opt=opt,lr=(0.5 if opt=='sgd' else 0.05),**kw); e=evaluate(a,b)
        print(f'{steps:5d} {rule:12s} {opt:4s} {str(kw.get("lam","")):5s} a_fmt(ntok,longest,yes)=[{a[0]:+.2f},{a[1]:+.2f},{a[2]:+.2f}] |a_fmt|={np.linalg.norm(a[:3]):.2f} b={b:+.3f} | test own {e[1]} other {e[2]} own-other {e[1]-e[2]:+d} fmt-only {e[3]} picks-longest {e[5]:.2f}')

