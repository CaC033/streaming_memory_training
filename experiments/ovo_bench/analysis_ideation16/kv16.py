
"""Round 16 family-2 / family-1 key-space premise checks on the 5 store-A KV dumps (results/lvb_kvcodec, ovo-29/30/32 data). CPU, zero GPU, read-only.
(A1) common-direction removal on the query side: score = (M q).k/16 for cache keys, own question tokens unchanged.
     M = I - alpha U U^T, U = top-r principal directions of this video's store keys (post-RoPE, centred), per layer & KV head;
     controls: U from another video (same layer/head), random orthonormal U. Also whitening M = (1-eta) I + eta s (C+lam I)^-1.
     Measure evidence share (all attention), evidence share inside store, store mass; layers 15/19/23, mean over 16 heads and prompt tokens.
(A2) family-1: are the top-attended non-evidence store entries similar (pre-RoPE keys, centred) to the evidence entries more than to a placebo span?
(A3) typicality: share of centred key energy on own top-8 directions, evidence vs competitors."""
import torch, numpy as np, json, sys, os, time
from scipy.stats import rankdata, spearmanr
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','8')))
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
VIDS=['f8DKD78BrQA','oZEVgDXJwCc','S8vPx-u9p_A','ihfjEFGdZdc','k2FIFQIYBvA']
LSEL=[15,19,23]
QJ={}
for l in open(f'{B}/data/lvb_full_stream.jsonl'):
    x=json.loads(l); QJ[(x['video_rel'],int(x['id']))]=x
def auroc(s,y):
    y=y.astype(bool); n1,n0=y.sum(),(~y).sum()
    if n1==0 or n0==0: return np.nan
    r=rankdata(s); return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))
rng=np.random.default_rng(16); g_t=torch.Generator().manual_seed(16)
# pass 1: per-video store-key statistics (post-RoPE for A1; pre-RoPE for A2/A3)
ST={}
DATA={}
for v in VIDS:
    d=torch.load(f'{B}/results/lvb_kvcodec/{v}.pt',map_location='cpu',weights_only=False)
    LAY=d['layers']; kind=d['kind'].numpy(); st=kind==1
    rec={'kind':kind,'chk':d['chk'].numpy(),'K':{},'Kpre':{},'Q':[]}
    for li in LSEL:
        j=LAY.index(li)
        K=d['K'][j].float(); rec['K'][li]=K
        rec['Kpre'][li]=d['Kpre'][j].float()
        Ks=K[:,torch.from_numpy(st)]                      # (4,Ns,256)
        mu=Ks.mean(1,keepdim=True); Xc=Ks-mu
        C=torch.einsum('gnd,gne->gde',Xc,Xc)/Xc.shape[1]   # covariance
        S2=torch.einsum('gnd,gne->gde',Ks,Ks)/Ks.shape[1]  # second moment (theory card uses second moment)
        ev,U=torch.linalg.eigh(C); U=U.flip(-1); ev=ev.flip(-1)
        ev2,U2=torch.linalg.eigh(S2)
        ST[(v,li)]=dict(U=U[:,:,:16],evals=ev,S2=S2,ev2=ev2,U2=U2)
    for x in d['questions']:
        rec['Q'].append(dict(id=int(x['id']),gt=int(x['gt']),pred=int(x['pred']),q={li:x['q'][li].float() for li in LSEL},kq={li:x['qkv'][li][0].float() for li in LSEL}))
    DATA[v]=rec; del d
    print('loaded',v,'store',int(st.sum()),'top-8 var share L15/19/23',[round(float(ST[(v,li)]['evals'][:,:8].sum()/ST[(v,li)]['evals'].sum()),3) for li in LSEL],flush=True)
def M_proj(U,alpha):  # (4,256,r)
    I=torch.eye(256).repeat(U.shape[0],1,1)
    return I-alpha*torch.einsum('gdr,ger->gde',U,U)
def M_white(S2,ev2,eta,U2=None,q=0.10):
    lam=torch.quantile(ev2,q,dim=-1)                  # per head
    I=torch.eye(256).repeat(S2.shape[0],1,1)
    inv=torch.einsum('gdk,gk,gek->gde',U2,1.0/(ev2+lam[:,None]),U2)
    s=ev2.mean(-1)                                     # scale so that the whitened map has comparable size
    return (1-eta)*I+eta*s[:,None,None]*inv
def rand_U(r):
    G=torch.randn(4,256,r,generator=g_t); Qm,_=torch.linalg.qr(G); return Qm
CONDS=[('base',None)]
for r in (8,16):
    for a in (0.5,1.0):
        CONDS+= [(f'own_r{r}_a{a}',('proj','own',r,a)),(f'oth_r{r}_a{a}',('proj','oth',r,a)),(f'rnd_r{r}_a{a}',('proj','rnd',r,a))]
for eta in (0.5,):
    CONDS+=[(f'own_white_e{eta}',('white','own',eta)),(f'oth_white_e{eta}',('white','oth',eta))]
RU={(li,r):rand_U(r) for li in LSEL for r in (8,16)}
MC={}
def getM(spec,v,li):
    if spec is None: return None
    if (spec,v,li) in MC: return MC[(spec,v,li)]
    MC[(spec,v,li)]=_getM(spec,v,li); return MC[(spec,v,li)]
def _getM(spec,v,li):
    vo=VIDS[(VIDS.index(v)+1)%len(VIDS)]
    src=v if spec[1]=='own' else vo
    if spec[0]=='proj':
        U=RU[(li,spec[2])] if spec[1]=='rnd' else ST[(src,li)]['U'][:,:,:spec[2]]
        return M_proj(U,spec[3])
    return M_white(ST[(src,li)]['S2'],ST[(src,li)]['ev2'],spec[2],ST[(src,li)]['U2'])
res=[]; a2=[]; T0=time.time()
for v in VIDS:
    R=DATA[v]; kind=R['kind']; chk=R['chk']; st=kind==1
    for x in R['Q']:
        qj=QJ.get((v,x['id']))
        if qj is None or qj.get('ev_a') is None: continue
        a,b=sorted([float(qj['ev_a']),float(qj['ev_b'])])
        if b-a>120: continue
        ev=st&(chk>=a-1e-6)&(chk<=b+1e-6)
        if ev.sum()==0: continue
        row=dict(video=v,id=x['id'],correct=int(x['gt']==x['pred']),nev=int(ev.sum()))
        for name,spec in CONDS:
            evs=[];evst=[];stm=[];rank=[]
            for li in LSEL:
                K=R['K'][li]; q=x['q'][li]; kq=x['kq'][li]; nt=q.shape[1]
                qg=q.view(4,4,nt,256)
                M=getM(spec,v,li)
                qm=qg if M is None else torch.einsum('gde,grte->grtd',M,qg)
                sc=torch.einsum('grtd,gnd->grtn',qm,K)/16.0
                so=torch.einsum('grtd,gmd->grtm',qg,kq)/16.0
                so=so.masked_fill(torch.ones(nt,nt,dtype=torch.bool).triu(1),float('-inf'))
                m=torch.maximum(sc.amax(-1),so.amax(-1))[...,None]
                ec=torch.exp(sc-m); eo=torch.exp(so-m); Z=ec.sum(-1,keepdim=True)+eo.sum(-1,keepdim=True)
                p=(ec/Z).mean(2).reshape(16,-1).numpy()    # mean over prompt tokens
                pe=p[:,ev].sum(1); ps=p[:,st].sum(1)
                evs.append(pe.mean()); evst.append((pe/ps).mean()); stm.append(ps.mean())
                # rank of best evidence entry among store entries (head-mean attention)
                ph=p.mean(0); sv=ph[st]; best=ph[ev].max(); rank.append(float((sv>best).sum()))
            row[name+'_ev']=float(np.mean(evs)); row[name+'_evst']=float(np.mean(evst)); row[name+'_store']=float(np.mean(stm)); row[name+'_rank']=float(np.median(rank))
        res.append(row); print('q',v,x['id'],round(time.time()-T0),flush=True)
        # A2/A3 on base attention, per layer, KV-group mean
        for li in LSEL:
            K=R['K'][li]; Kp=R['Kpre'][li]; q=x['q'][li]; kq=x['kq'][li]; nt=q.shape[1]; qg=q.view(4,4,nt,256)
            sc=torch.einsum('grtd,gnd->grtn',qg,K)/16.0; so=torch.einsum('grtd,gmd->grtm',qg,kq)/16.0
            so=so.masked_fill(torch.ones(nt,nt,dtype=torch.bool).triu(1),float('-inf'))
            m=torch.maximum(sc.amax(-1),so.amax(-1))[...,None]; ec=torch.exp(sc-m); eo=torch.exp(so-m); Z=ec.sum(-1,keepdim=True)+eo.sum(-1,keepdim=True)
            p=(ec/Z).mean((1,2)).numpy()                    # (4,N) per KV group
            U8=ST[(v,li)]['U'][:,:,:8]
            for g in range(4):
                Xs=Kp[g][torch.from_numpy(st)].numpy(); mu=Xs.mean(0)
                Xc=Kp[g].numpy()-mu; Xu=Xc/(np.linalg.norm(Xc,axis=1,keepdims=True)+1e-6)
                cev=Xc[ev].mean(0); cev/=np.linalg.norm(cev)+1e-6
                L=b-a+1
                cand=[s for s in range(int(chk[st].min()),int(chk[st].max()-L)) if (s+L<a-60 or s>b+60)]
                okp=False
                for _ in range(20):
                    s0=int(rng.choice(cand)); P=st&(chk>=s0)&(chk<=s0+L)
                    if P.sum()>0: okp=True; break
                if not okp: continue
                cpl=Xc[P].mean(0); cpl/=np.linalg.norm(cpl)+1e-6
                pool=st&~((chk>=a-8)&(chk<=b+8))&~P
                idx=np.where(pool)[0]; k=max(8,int(0.01*st.sum()))
                top=idx[np.argsort(-p[g][idx])[:k]]; istop=np.isin(idx,top)
                se=Xu[idx]@cev; sp=Xu[idx]@cpl
                # typicality on post-RoPE own top-8 directions
                Kc=(K[g].numpy()-K[g].numpy()[st].mean(0)); pr=Kc@U8[g].numpy(); typ=(pr**2).sum(1)/((Kc**2).sum(1)+1e-6)
                a2.append(dict(video=v,id=x['id'],correct=row['correct'],li=li,g=g,auc_ev=auroc(se,istop),auc_pl=auroc(sp,istop),
                   rho_ev=spearmanr(p[g][idx],se)[0],rho_pl=spearmanr(p[g][idx],sp)[0],
                   typ_ev=float(typ[ev].mean()),typ_top=float(typ[top].mean()),typ_all=float(typ[idx].mean()),
                   rho_typ=spearmanr(p[g][idx],typ[idx])[0], simtop_ev=float(se[istop].mean()), simrest_ev=float(se[~istop].mean())))
    print('done',v,len(res),flush=True)
import csv
with open('kv16_A1.csv','w') as f:
    w=csv.DictWriter(f,list(res[0].keys())); w.writeheader(); [w.writerow(r) for r in res]
with open('kv16_A2.csv','w') as f:
    w=csv.DictWriter(f,list(a2[0].keys())); w.writeheader(); [w.writerow(r) for r in a2]
print('A1 rows',len(res),'A2 rows',len(a2),'JOB_DONE')

