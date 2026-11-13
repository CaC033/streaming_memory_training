
import json,glob,ast,numpy as np,collections
out=collections.defaultdict(list)
for f in sorted(glob.glob('results/r91/lvb/v/*.jsonl')):
    Q=[]
    for l in open(f):
        r=json.loads(l)
        if r.get('kind')!='q': continue
        a=r['att']; a=ast.literal_eval(a) if isinstance(a,str) else a
        Q.append((r['id'],a))
    for cond in Q[0][1]:
        G=[np.array(q[1][cond]['groups'],float) for q in Q]   # per q: 8 x ng
        M=[np.array(q[1][cond]['mass'],float) for q in Q]
        for qi,(qid,a) in enumerate(Q):
            g=G[qi]; p=g/np.maximum(g.sum(1,keepdims=True),1e-12); ng=p.shape[1]
            ent=-(p*np.log(np.maximum(p,1e-12))).sum(1)/np.log(ng)
            # question-dependence: corr with mean distribution of OTHER questions of same video
            others=[G[j]/np.maximum(G[j].sum(1,keepdims=True),1e-12) for j in range(len(Q)) if j!=qi and G[j].shape==g.shape]
            cq=[np.corrcoef(p[L],np.mean([o[L] for o in others],0))[0,1] for L in range(8)] if others else [np.nan]*8
            last=p[:,-1]; top=np.sort(p,1)[:,::-1][:,:3].sum(1)
            out[cond].append(dict(id=qid,ng=ng,mass=M[qi].tolist(),ent=ent.tolist(),corr_other_q=cq,last=last.tolist(),top3=top.tolist()))
    # own vs other same question
json.dump(out,open('analysis_ovo94/devil/r91_att_summary.json','w'))
for cond,v in out.items():
    ms=np.array([x['mass'] for x in v]); en=np.array([x['ent'] for x in v]); cq=np.array([x['corr_other_q'] for x in v]); la=np.array([x['last'] for x in v]); t3=np.array([x['top3'] for x in v])
    print(cond,'mass',ms.mean(0).round(3).tolist(),'| ent',en.mean(0).round(2).tolist(),'| corr with other questions same video',np.nanmean(cq,0).round(2).tolist(),'| last group',la.mean(0).round(3).tolist(),'| top3',t3.mean(0).round(2).tolist(),'ng',v[0]['ng'])

