
import json, glob, numpy as np, csv, os, sys
D='results/r40_pooled'; FULL=[3,7,11,15,19,23,27,31]
HEADS=[(15,1),(15,6),(15,8),(15,11),(15,15),(19,2),(19,11),(19,14)]
HI=[(FULL.index(l),h) for l,h in HEADS]; MID=[FULL.index(l) for l in (15,19,23)]
rows={}
for f in sorted(glob.glob(D+'/full_p*.jsonl')):
    for l in open(f):
        try: r=json.loads(l)
        except Exception: continue
        rows[r['id']]=r
out=open('analysis_ideation15/pooled_perq.csv','w'); w=csv.writer(out)
segout=open('analysis_ideation15/pooled_chunks.jsonl','w')
hdr=['id','video','grp','role','gt','nC','e0','e1','ks0','ks1','nsuffix']+[f'lg{c}{i}' for c in 'FCOQ' for i in range(4)]+['tokF_ev','tokF_all','tokC_all','shF_heads','shC_heads','shF_mid','shC_mid','ctxF_heads','ctxC_heads']
w.writerow(hdr); n=0
for i,r in rows.items():
    p=f'{D}/npz/{i}_full.npz'
    if not os.path.exists(p) or 'lgC' not in r: continue
    z=np.load(p); nC=r['nC']; e0,e1=r['evk']; ks0,ks1=r['ks']; evk=np.arange(e0,e1+1)
    A=z['attF_mean'].astype(float); AC=z['attC_mean'].astype(float); ntok=z['ntokF'][:nC].astype(float)
    nCc=ks1-ks0+1; evc=evk-ks0
    def sh(X,idx,sel): return float(np.mean([X[a,b,idx].sum() for a,b in sel]))
    allmid=[(a,b) for a in MID for b in range(16)]
    vals=[i,r['video'],r.get('grp'),r.get('role'),r['gt'],nC,e0,e1,ks0,ks1,r.get('nsuffix')]+list(r['lgF'])+list(r['lgC'])+list(r['lgO'])+list(r['lgQ'])
    vals+= [ntok[evk].sum(), ntok.sum(), float(z['ntokC'][:nCc].sum())]
    vals+= [sh(A,evk,HI), sh(AC,evc,HI), sh(A,evk,allmid), sh(AC,evc,allmid), sh(A,np.arange(nC),HI), sh(AC,np.arange(nCc),HI)]
    w.writerow(vals); n+=1
    # per-chunk attention at evidence heads (mean over heads) and mid layers, full condition
    segout.write(json.dumps(dict(id=i,ntok=ntok.astype(int).tolist(),aH=np.round(np.mean([A[a,b,:nC] for a,b in HI],0),7).tolist(),aM=np.round(np.mean([A[a,b,:nC] for a,b in allmid],0),7).tolist()))+'\n')
print('pooled rows',n)
# ovo-39
D9='results/r39'; R9={}
for f in sorted(glob.glob(D9+'/mask_p*.jsonl')):
    for l in open(f):
        try: r=json.loads(l)
        except Exception: continue
        R9.setdefault(r['id'],r)
o=open('analysis_ideation15/r39_cond.csv','w'); w=csv.writer(o)
w.writerow(['id','video','role','gt','nC','e0','e1','cond','lg0','lg1','lg2','lg3','sh_heads','removed_rank_mass','rank_ev_frac','lgQ0','lgQ1','lgQ2','lgQ3','lgC0','lgC1','lgC2','lgC3','logsd_bg','qfrac'])
for i,r in R9.items():
    z=np.load(f'{D9}/npz/{i}_mask.npz'); names=list(z['names']); ev=z['ev_mean']; rank=z['rank'].astype(float)
    shd={n:float(np.mean([ev[j][a,b] for a,b in HI])) for j,n in enumerate(names)}
    e0,e1=r['evk']; nC=r['nC']; tot=rank.sum(); evm=np.zeros(len(rank),bool); evm[e0:e1+1]=True
    bg=rank[~evm]; logsd=float(np.std(np.log(bg[bg>0])))
    base=[i,r['video'],r['role'],r['gt'],nC,e0,e1]
    tail=list(r['lgQ'])+list(r['lgC38'])+[logsd,0]
    w.writerow(base+['base']+list(r['lgF'])+[shd['base'],0.0,rank[evm].sum()/tot]+tail)
    for n,d in r['conds'].items():
        w.writerow(base+[n]+list(d['lg'])+[shd.get(n,np.nan),d['removed_rank_mass'],rank[evm].sum()/tot]+tail)
    # chunk-level rank for top-k mass curve
print('r39 rows',len(R9))
np.save('analysis_ideation15/_done.npy',np.array([1]))
