
import torch, numpy as np, json, sys, os
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench')
from r29lib import *
from scipy.stats import spearmanr
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','8')))
LAYS=[3,7,11,15,19,23,27,31]; MID=[3,4,5]
def kmeans(X,K=32,it=25,seed=0):
    rng=np.random.default_rng(seed); n=len(X); C=X[rng.choice(n,1)]
    for _ in range(K-1):   # kmeans++
        d=np.min(((X[:,None,:]-C[None])**2).sum(-1),1) if len(C)<4 else np.min(np.stack([((X-c)**2).sum(1) for c in C]),0)
        C=np.vstack([C,X[rng.choice(n,p=d/d.sum())]])
    for _ in range(it):
        lab=np.argmax(X@C.T - 0.5*(C*C).sum(1)[None],1)
        for k in range(K):
            m=lab==k
            if m.any(): C[k]=X[m].mean(0)
    lab=np.argmax(X@C.T - 0.5*(C*C).sum(1)[None],1); return lab,C
res={}; CENT={}; KEYS={}
for v in VIDS:
    d=torch.load(f'{B}/results/lvb_kvcodec/{v}.pt',map_location='cpu',weights_only=False); z=load(v)
    S=np.where(z['kind']==1)[0]; chk=z['chk'][S].astype(float)
    KEYS[v]={}
    for j in MID:
        Kv=d['K'][j].float().numpy()[:,S,:]     # (4,nS,256) post k_norm + RoPE
        Kn=Kv/np.linalg.norm(Kv,axis=-1,keepdims=True)
        X=np.concatenate([Kn[g] for g in range(4)],1)/2.0   # (nS,1024) unit norm
        lab,C=kmeans(X.astype(np.float32)); KEYS[v][j]=(Kn,X,lab); CENT[(v,j)]=C
    del d
    res[v]=dict(S=S,chk=chk,z=z)
out=[]; rows={v:[] for v in VIDS}
rng=np.random.default_rng(1)
for vi,v in enumerate(VIDS):
    S=res[v]['S']; chk=res[v]['chk']; z=res[v]['z']; nS=len(S); T=chk.max()
    ov=VIDS[(vi+1)%len(VIDS)]
    for i,qid in enumerate(z['qid']):
        ab=span(v,qid)
        if ab is None: continue
        y=inspan(chk,ab)
        if not y.any() or (ab[1]-ab[0])>120: continue
        mid=(ab[0]+ab[1])/2; far=np.abs(chk-mid)>30+ (ab[1]-ab[0])/2
        # placebo span: same width, >= 120 s away from evidence
        w=ab[1]-ab[0]; cands=[a for a in np.arange(0,T-w,max(1,w)) if abs(a+w/2-mid)>120+w and ((chk>=a)&(chk<=a+w)).any()]
        if not cands: continue
        a0=float(rng.choice(cands)); yp=(chk>=a0)&(chk<=a0+w)
        farp=np.abs(chk-(a0+w/2))>30+w/2
        r=dict(qid=int(qid),correct=bool(z['pred'][i]==z['gt'][i]),nE=int(y.sum()))
        for j in MID:
            Kn,X,lab=KEYS[v][j]
            att=z['A'][i,j][:,S].mean(0)                       # mean over 16 heads, prompt-token mean
            simE=np.mean([ (Kn[g]@Kn[g][y].T).max(1) for g in range(4)],0)
            simP=np.mean([ (Kn[g]@Kn[g][yp].T).max(1) for g in range(4)],0)
            Bm=far&~y&~yp
            def enr(sim,Bmask):
                b=np.where(Bmask)[0]; k=max(1,int(round(0.05*len(b)))); top=b[np.argsort(-sim[b])[:k]]
                return float(att[top].sum()/att[b].sum()/(k/len(b)))
            r[f'rhoE{j}']=float(spearmanr(simE[Bm],att[Bm])[0]); r[f'rhoP{j}']=float(spearmanr(simP[Bm],att[Bm])[0])
            r[f'enrE{j}']=enr(simE,Bm); r[f'enrP{j}']=enr(simP,Bm)
            # how similar are evidence keys to the rest: mean of top-20 similarity among far entries vs placebo's
            r[f'nnE{j}']=float(np.sort(simE[Bm])[-20:].mean()); r[f'nnP{j}']=float(np.sort(simP[Bm])[-20:].mean())
            # cluster counting on last-token attention (exact softmax per head): s = log Alast + const
            AL=z['Alast'][i,j][:,S].astype(np.float64)+1e-30; s=np.log(AL)    # (16,nS)
            n=np.bincount(lab,minlength=32).astype(float); nn=n[lab]
            labo=np.argmax(X@CENT[(ov,j)].T-0.5*(CENT[(ov,j)]**2).sum(1)[None],1)
            Ko,Xo,labov=KEYS[ov][j]; no=np.bincount(labov,minlength=32).astype(float)[labo]   # other video's cluster sizes
            perm=lab[rng.permutation(nS)]; npm=n[perm]
            def share(ss): p=np.exp(ss-ss.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); return float(p[:,y].sum(1).mean())
            r[f'sh0_{j}']=share(s)
            for al in (0.5,1.0):
                r[f'shN{al}_{j}']=share(s-al*np.log(nn)[None]); r[f'shNo{al}_{j}']=share(s-al*np.log(no)[None]); r[f'shNp{al}_{j}']=share(s-al*np.log(npm)[None])
            for be in (0.5,1.0):
                cm=np.stack([np.bincount(lab,weights=s[h],minlength=32)/np.maximum(n,1) for h in range(16)])
                r[f'shB{be}_{j}']=share(s-be*cm[:,lab])
                cmo=np.stack([np.bincount(labo,weights=s[h],minlength=32)/np.maximum(np.bincount(labo,minlength=32),1) for h in range(16)])
                r[f'shBo{be}_{j}']=share(s-be*cmo[:,labo])
            r[f'evclus_{j}']=float(np.mean(nn[y]/nS)); r[f'allclus_{j}']=float(np.mean(nn/nS))
            r[f'bigfrac_{j}']=float(np.mean(nn[y]>np.median(nn)))
        rows[v].append(r)
json.dump(rows,open(f'{B}/analysis_ideation16/keys16_rows.json','w'))
nq=sum(len(x) for x in rows.values())
out.append(f'keys16: {nq} questions (evidence span <= 120 s with store entries, placebo span found), 5 videos, store-A keys at layers 15/19/23 (post k_norm + RoPE). CIs: 2000 video resamples (5 videos: wide).')
def M(key): return lambda vs: float(np.nanmean([r[key] for v in vs for r in rows[v]]))
def Md(k1,k2): return lambda vs: float(np.nanmean([r[k1]-r[k2] for v in vs for r in rows[v]]))
def Mr(k1,k2): return lambda vs: float(np.nanmedian([r[k1]/r[k2] for v in vs for r in rows[v]]))
for j in MID:
    L=LAYS[j]; out.append(f'-- layer {L}')
    out.append(f'  Spearman(similarity to evidence keys, answer attention) over far entries: {fmt(boot(M(f"rhoE{j}"),VIDS))}; same with placebo span: {fmt(boot(M(f"rhoP{j}"),VIDS))}; diff {fmt(boot(Md(f"rhoE{j}",f"rhoP{j}"),VIDS))}')
    out.append(f'  attention enrichment of the 5% far entries most similar to evidence: {fmt(boot(M(f"enrE{j}"),VIDS),2)}; placebo: {fmt(boot(M(f"enrP{j}"),VIDS),2)}; diff {fmt(boot(Md(f"enrE{j}",f"enrP{j}"),VIDS),2)}')
    out.append(f'  mean cosine of 20 nearest far entries: evidence {fmt(boot(M(f"nnE{j}"),VIDS))} vs placebo {fmt(boot(M(f"nnP{j}"),VIDS))}')
    out.append(f'  evidence cluster size / store: {fmt(boot(M(f"evclus_{j}"),VIDS))} vs entry average {fmt(boot(M(f"allclus_{j}"),VIDS))}; share of evidence entries in above-median clusters {fmt(boot(M(f"bigfrac_{j}"),VIDS))}')
    out.append(f'  last-token evidence share (store-normalised, head mean) base {fmt(boot(M(f"sh0_{j}"),VIDS),4)}')
    for al in (0.5,1.0):
        out.append(f'   -{al} log n: median ratio own clusters {fmt(boot(Mr(f"shN{al}_{j}",f"sh0_{j}"),VIDS))}; other-video clusters {fmt(boot(Mr(f"shNo{al}_{j}",f"sh0_{j}"),VIDS))}; permuted labels {fmt(boot(Mr(f"shNp{al}_{j}",f"sh0_{j}"),VIDS))}')
    for be in (0.5,1.0):
        out.append(f'   -{be} x cluster-mean score: median ratio own {fmt(boot(Mr(f"shB{be}_{j}",f"sh0_{j}"),VIDS))}; other-video centroids {fmt(boot(Mr(f"shBo{be}_{j}",f"sh0_{j}"),VIDS))}')
cw=[(r['correct']) for v in VIDS for r in rows[v]]; out.append(f'correct {sum(cw)} / wrong {len(cw)-sum(cw)}')
for flag in (True,False):
    sub={v:[r for r in rows[v] if r['correct']==flag] for v in VIDS}
    j=4; out.append(f'  L19 {"correct" if flag else "wrong"} n={sum(len(x) for x in sub.values())}: enrichment evidence-similar {np.nanmean([r[f"enrE{j}"] for v in VIDS for r in sub[v]]):.2f} placebo {np.nanmean([r[f"enrP{j}"] for v in VIDS for r in sub[v]]):.2f}; -1 log n ratio {np.nanmedian([r[f"shN1.0_{j}"]/r[f"sh0_{j}"] for v in VIDS for r in sub[v]]):.3f}')
open(f'{B}/analysis_ideation16/keys16_out.txt','w').write('\n'.join(out)+'\n'); print('\n'.join(out))

