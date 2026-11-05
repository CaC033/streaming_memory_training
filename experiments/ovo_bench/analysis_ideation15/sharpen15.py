
import json, numpy as np, csv
P={}
for r in csv.DictReader(open('analysis_ideation15/pooled_perq.csv')): P[int(r['id'])]=r
o=open('analysis_ideation15/sharpen_sim.csv','w'); w=csv.writer(o)
ps=[1,1.5,2,3,4]; w.writerow(['id','span']+[f'sh_p{p}' for p in ps]+['sh_gate99','sh_gate999','n_bg_above99'])
for l in open('analysis_ideation15/pooled_chunks.jsonl'):
    r=json.loads(l); i=r['id']; p_=P[i]; nC=int(p_['nC']); e0,e1=int(p_['e0']),int(p_['e1']); L=e1-e0+1
    nt=np.maximum(np.array(r['ntok'],float),1); a=np.array(r['aH'],float); pt=np.maximum(a/nt,1e-12)
    rng=np.random.default_rng(i); far=[s for s in range(0,nC-L) if s+L<=e0-30 or s>=e1+30]
    spans=[('evidence',np.arange(e0,e1+1))]+([('placebo',np.arange(rng.choice(far),0)+0)] if False else [])
    if far: s0=rng.choice(far); spans.append(('placebo',np.arange(s0,s0+L)))
    for nm,ev in spans:
        m=np.zeros(nC,bool); m[ev]=True; out=[]
        for p in ps:
            x=nt*pt**p; out.append(x[m].sum()/x.sum())
        bg=pt[~m]
        if len(bg)<10: continue
        for q in (99,99.9):
            thr=np.percentile(bg,q); g=pt>thr; x=a*g; out.append(x[m].sum()/max(x.sum(),1e-30))
        out.append(int((bg>np.percentile(bg,99)).sum()))
        w.writerow([i,nm]+out)
o.close(); print('ok')
