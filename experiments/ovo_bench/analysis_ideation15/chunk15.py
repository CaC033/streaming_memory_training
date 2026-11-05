
import json, numpy as np, csv, gzip
P={}
for r in csv.DictReader(open('analysis_ideation15/pooled_perq.csv')): P[int(r['id'])]=r
o=open('analysis_ideation15/chunk_premise.csv','w'); w=csv.writer(o)
w.writerow(['id','which','span','L','nC','rank_seg_grid','nseg_grid','rank_seg_oracle','nseg_oracle','sh_raw','sh_onevote_grid','sh_onevote_oracle','auc_tok','ratio_bg_above_evmed','best_rank_chunk','frac_ev_top64','frac_ev_top256','any_top64','any_top256','logsd_bg_tok'])
def segs_grid(nC,S=10): return [np.arange(s,min(s+S,nC)) for s in range(0,nC,S)]
def segs_oracle(nC,e0,e1,S=10):
    out=[]; 
    for a,b in [(0,e0),(e1+1,nC)]:
        out+= [np.arange(s,min(s+S,b)) for s in range(a,b,S)]
    out.append(np.arange(e0,e1+1)); return out
def stats_(a,nt,ev,nC):
    pt=a/np.maximum(nt,1); evm=np.zeros(nC,bool); evm[ev]=True
    res={}
    for nm,S in [('grid',segs_grid(nC)),('oracle',segs_oracle(nC,ev[0],ev[-1]))]:
        mean=np.array([a[s].sum()/max(nt[s].sum(),1) for s in S]); isev=np.array([evm[s].any() for s in S])
        evfrac=np.array([evm[s].mean() for s in S])
        best=mean[isev].max(); res['rank_seg_'+nm]=int((mean>best).sum()+1); res['nseg_'+nm]=len(S)
        res['sh_onevote_'+nm]=float((mean*evfrac).sum()/mean.sum())
    res['sh_raw']=float(a[ev].sum()/a.sum())
    bg=pt[~evm]; e=pt[evm]
    from itertools import product
    # AUC via ranks
    allv=np.concatenate([e,bg]); rk=allv.argsort().argsort()+1; res['auc_tok']=float((rk[:len(e)].sum()-len(e)*(len(e)+1)/2)/(len(e)*len(bg)))
    res['ratio_bg_above_evmed']=float((bg>np.median(e)).sum()/len(e))
    order=np.argsort(-a); pos=np.empty(nC,int); pos[order]=np.arange(nC)
    res['best_rank_chunk']=int(pos[ev].min()+1); res['frac_ev_top64']=float((pos[ev]<64).mean()); res['frac_ev_top256']=float((pos[ev]<256).mean())
    res['any_top64']=int((pos[ev]<64).any()); res['any_top256']=int((pos[ev]<256).any())
    b=bg[bg>0]; res['logsd_bg_tok']=float(np.std(np.log(b)))
    return res
cols=['rank_seg_grid','nseg_grid','rank_seg_oracle','nseg_oracle','sh_raw','sh_onevote_grid','sh_onevote_oracle','auc_tok','ratio_bg_above_evmed','best_rank_chunk','frac_ev_top64','frac_ev_top256','any_top64','any_top256','logsd_bg_tok']
for l in open('analysis_ideation15/pooled_chunks.jsonl'):
    r=json.loads(l); i=r['id']; p=P[i]; nC=int(p['nC']); e0,e1=int(p['e0']),int(p['e1']); nt=np.array(r['ntok'],float); L=e1-e0+1
    rng=np.random.default_rng(i); far=[s for s in range(0,nC-L) if s+L<=e0-30 or s>=e1+30]
    plc=rng.choice(far) if far else None
    for which in ['aH','aM']:
        a=np.array(r[which],float)
        for span,ev in [('evidence',np.arange(e0,e1+1))]+([('placebo',np.arange(plc,plc+L))] if plc is not None else []):
            s=stats_(a,nt,ev,nC); w.writerow([i,which,span,L,nC]+[s[c] for c in cols])
o.close()
# hidden-state direction test
import os
o=open('analysis_ideation15/resid_dir.csv','w'); w=csv.writer(o); w.writerow(['id','layer','cosFC','cosOC','cosFO','projF_on_C','nFQ','nCQ','nOQ'])
for i in P:
    f=f'results/r40_pooled/npz/{i}_full.npz'
    if not os.path.exists(f): continue
    z=np.load(f); F,C,O,Q=[z[k].astype(np.float64) for k in ('resF','resC','resO','resQ')]
    for Lr in [7,11,15,19,23,27,31]:
        f_,c_,o_=F[Lr]-Q[Lr],C[Lr]-Q[Lr],O[Lr]-Q[Lr]
        cs=lambda x,y: float(x@y/np.linalg.norm(x)/np.linalg.norm(y))
        w.writerow([i,Lr,cs(f_,c_),cs(o_,c_),cs(f_,o_),float(f_@c_/(c_@c_)),np.linalg.norm(f_),np.linalg.norm(c_),np.linalg.norm(o_)])
o.close(); print('done')
