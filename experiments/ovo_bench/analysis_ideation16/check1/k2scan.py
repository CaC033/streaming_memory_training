"""Check 1 / card 2: per layer x per head scan of query-side common-direction removal and whitening on the 5 store-A KV dumps
(results/lvb_kvcodec, same data and question filter as analysis_ideation16/kv16.py). CPU, read-only.
score to cache keys = (M q).k / 16, own prompt keys unchanged (as kv16). Measure per query head: evidence share inside the store
(mean over prompt tokens of attention, evidence mass / store mass). Output: log ratio vs unmodified, per question x layer x head x config."""
import torch, numpy as np, json, os, time
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','8')))
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
VIDS=['f8DKD78BrQA','oZEVgDXJwCc','S8vPx-u9p_A','ihfjEFGdZdc','k2FIFQIYBvA']; LSEL=[15,19,23]
QJ={}
for l in open(f'{B}/data/lvb_full_stream.jsonl'):
    x=json.loads(l); QJ[(x['video_rel'],int(x['id']))]=x
g_t=torch.Generator().manual_seed(16)
ST={}; DATA={}
for v in VIDS:
    d=torch.load(f'{B}/results/lvb_kvcodec/{v}.pt',map_location='cpu',weights_only=False)
    LAY=d['layers']; kind=d['kind'].numpy(); st=kind==1
    rec={'kind':kind,'chk':d['chk'].numpy(),'K':{},'Q':[]}
    for li in LSEL:
        K=d['K'][LAY.index(li)].float(); rec['K'][li]=K
        Ks=K[:,torch.from_numpy(st)]; Xc=Ks-Ks.mean(1,keepdim=True)
        C=torch.einsum('gnd,gne->gde',Xc,Xc).double()/Xc.shape[1]; S2=torch.einsum('gnd,gne->gde',Ks,Ks).double()/Ks.shape[1]
        ev,Uc=torch.linalg.eigh(C); Uc=Uc.flip(-1)[:,:,:16].float()
        ev2,U2=torch.linalg.eigh(S2); ev2=ev2.clamp_min(0)
        W={}
        for qn,qq in (('q10',0.10),('q01',0.01)):
            lam=torch.quantile(ev2,qq,dim=-1); inv=torch.einsum('gdk,gk,gek->gde',U2,1.0/(ev2+lam[:,None]),U2)
            W[qn]=(ev2.mean(-1)[:,None,None]*inv).float()
        ST[(v,li)]=dict(U=Uc,W=W)
    for x in d['questions']:
        rec['Q'].append(dict(id=int(x['id']),gt=int(x['gt']),pred=int(x['pred']),q={li:x['q'][li].float() for li in LSEL},kq={li:x['qkv'][li][0].float() for li in LSEL}))
    DATA[v]=rec; del d; print('loaded',v,flush=True)
RU={}
for li in LSEL:
    G=torch.randn(4,256,16,generator=g_t); RU[li],_=torch.linalg.qr(G)
RS=[4,8,16]; AL=[0.25,0.5,1.0]; ETA=[0.25,0.5,1.0]
CONF=[]
for r in RS:
    for a in AL:
        for s in ['own','o1','o2','o3','o4','rnd']: CONF.append(('proj',r,a,s))
for e in ETA:
    for qn in ('q10','q01'):
        for s in ['own','o1','o2','o3','o4']: CONF.append(('white',qn,e,s))
json.dump([list(map(str,c)) for c in CONF],open('k2_conf.json','w'))
def src(v,s): return v if s=='own' else VIDS[(VIDS.index(v)+int(s[1]))%5]
def evshare(sc,so,ev,st):
    m=torch.maximum(sc.amax(-1),so.amax(-1))[...,None]; ec=torch.exp(sc-m); eo=torch.exp(so-m)
    p=(ec/(ec.sum(-1,keepdim=True)+eo.sum(-1,keepdim=True))).mean(2).reshape(16,-1)
    pe=p[:,ev].sum(1); ps=p[:,st].sum(1); return (pe/ps).numpy(), pe.numpy()
meta=[]; LR=[]; BASE=[]; T0=time.time()
for v in VIDS:
    Rr=DATA[v]; kind=Rr['kind']; chk=Rr['chk']; st=kind==1
    for x in Rr['Q']:
        qj=QJ.get((v,x['id']))
        if qj is None or qj.get('ev_a') is None: continue
        a,b=sorted([float(qj['ev_a']),float(qj['ev_b'])])
        if b-a>120: continue
        ev=st&(chk>=a-1e-6)&(chk<=b+1e-6)
        if ev.sum()==0: continue
        evt=torch.from_numpy(ev); stt=torch.from_numpy(st)
        lr=np.zeros((3,16,len(CONF)),np.float32); base=np.zeros((3,16,2),np.float32)
        for il,li in enumerate(LSEL):
            K=Rr['K'][li]; q=x['q'][li]; kq=x['kq'][li]; nt=q.shape[1]; qg=q.view(4,4,nt,256)
            sc=torch.einsum('grtd,gnd->grtn',qg,K)/16.0
            so=torch.einsum('grtd,gmd->grtm',qg,kq)/16.0
            so=so.masked_fill(torch.ones(nt,nt,dtype=torch.bool).triu(1),float('-inf'))
            b0,pe0=evshare(sc,so,evt,stt); base[il,:,0]=b0; base[il,:,1]=pe0
            cache={}
            for j,cf in enumerate(CONF):
                if cf[0]=='proj':
                    _,r,a,s=cf
                    key=('p',s)
                    if key not in cache:
                        Uu=RU[li] if s=='rnd' else ST[(src(v,s),li)]['U']
                        qU=torch.einsum('grtd,gdk->grtk',qg,Uu); KU=torch.einsum('gnd,gdk->gnk',K,Uu)
                        cache[key]={rr:torch.einsum('grtk,gnk->grtn',qU[...,:rr],KU[...,:rr])/16.0 for rr in RS}
                    s2=sc-a*cache[key][r]
                else:
                    _,qn,e,s=cf; key=('w',qn,s)
                    if key not in cache:
                        Wm=ST[(src(v,s),li)]['W'][qn]; cache[key]=torch.einsum('grtd,gde,gne->grtn',qg,Wm,K)/16.0
                    s2=(1-e)*sc+e*cache[key]
                b1,_=evshare(s2,so,evt,stt); lr[il,:,j]=np.log(np.maximum(b1,1e-12))-np.log(np.maximum(b0,1e-12))
            del cache
        LR.append(lr); BASE.append(base); meta.append(dict(video=v,id=x['id'],correct=int(x['gt']==x['pred']),nev=int(ev.sum())))
        print('q',v,x['id'],round(time.time()-T0),flush=True)
np.savez_compressed('k2scan.npz',lr=np.stack(LR).astype(np.float16),base=np.stack(BASE),meta=np.array(json.dumps(meta)),conf=np.array(json.dumps([list(map(str,c)) for c in CONF])))
print('rows',len(meta),'JOB_DONE')
