
"""Round 16 family-2 value-side check (CPU, zero GPU, read-only): store-A dumps, layers 15/19/23.
typV = share of centred value energy on this video's top-8 value directions (1 - typV = 'surprise' residual share).
Compare evidence entries vs top-1% attended non-evidence entries; and cos(store readout, video mean value) for wrong vs correct."""
import torch, numpy as np, json, os, csv
from scipy.stats import spearmanr
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','8')))
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
VIDS=['f8DKD78BrQA','oZEVgDXJwCc','S8vPx-u9p_A','ihfjEFGdZdc','k2FIFQIYBvA']; LSEL=[15,19,23]
QJ={}
for l in open(f'{B}/data/lvb_full_stream.jsonl'):
    x=json.loads(l); QJ[(x['video_rel'],int(x['id']))]=x
out=[]
for v in VIDS:
    d=torch.load(f'{B}/results/lvb_kvcodec/{v}.pt',map_location='cpu',weights_only=False)
    LAY=d['layers']; kind=d['kind'].numpy(); chk=d['chk'].numpy(); st=kind==1; stt=torch.from_numpy(st)
    for li in LSEL:
        j=LAY.index(li); K=d['K'][j].float(); V=d['V'][j].float()
        Vs=V[:,stt]; mu=Vs.mean(1,keepdim=True); Vc=V-mu
        ev_,U=torch.linalg.eigh(torch.einsum('gnd,gne->gde',Vs-mu,Vs-mu)/Vs.shape[1]); U8=U.flip(-1)[:,:,:8]
        typ=((torch.einsum('gnd,gdr->gnr',Vc,U8)**2).sum(-1)/((Vc**2).sum(-1)+1e-6)).numpy()   # (4,N)
        for x in d['questions']:
            qj=QJ.get((v,int(x['id'])))
            if qj is None or qj.get('ev_a') is None: continue
            a,b=sorted([float(qj['ev_a']),float(qj['ev_b'])])
            if b-a>120: continue
            ev=st&(chk>=a-1e-6)&(chk<=b+1e-6)
            if ev.sum()==0: continue
            q=x['q'][li].float(); kq=x['qkv'][li][0].float(); nt=q.shape[1]; qg=q.view(4,4,nt,256)
            sc=torch.einsum('grtd,gnd->grtn',qg,K)/16.0; so=torch.einsum('grtd,gmd->grtm',qg,kq)/16.0
            so=so.masked_fill(torch.ones(nt,nt,dtype=torch.bool).triu(1),float('-inf'))
            m=torch.maximum(sc.amax(-1),so.amax(-1))[...,None]; ec=torch.exp(sc-m); eo=torch.exp(so-m); Z=ec.sum(-1,keepdim=True)+eo.sum(-1,keepdim=True)
            p=(ec/Z).mean((1,2))                                  # (4,N)
            pool=st&~((chk>=a-8)&(chk<=b+8)); idx=np.where(pool)[0]; k=max(8,int(0.01*st.sum()))
            for g in range(4):
                pg=p[g].numpy(); top=idx[np.argsort(-pg[idx])[:k]]
                ps=p[g]*stt; os_=(ps[:,None]*V[g]).sum(0)/ps.sum()       # store readout
                vev=V[g][torch.from_numpy(ev)].mean(0)
                cmu=float(torch.nn.functional.cosine_similarity(os_-0*mu[g,0],mu[g,0],dim=0))
                # centred readout: share explained by evidence-centroid direction vs common
                oc=os_-mu[g,0]; e_=vev-mu[g,0]
                out.append(dict(video=v,id=int(x['id']),correct=int(x['gt']==x['pred']),li=li,g=g,
                    typV_ev=float(typ[g][ev].mean()),typV_top=float(typ[g][top].mean()),typV_all=float(typ[g][idx].mean()),
                    rho_typV_att=spearmanr(pg[idx],typ[g][idx])[0], cos_readout_mean=cmu,
                    cos_centred_readout_ev=float(torch.nn.functional.cosine_similarity(oc,e_,dim=0)),
                    typV_readout=float(((oc@U8[g])**2).sum()/((oc**2).sum()+1e-9))))
    print('done',v,len(out),flush=True); del d
with open('val16.csv','w') as f:
    w=csv.DictWriter(f,list(out[0].keys())); w.writeheader(); [w.writerow(r) for r in out]
print('JOB_DONE')

