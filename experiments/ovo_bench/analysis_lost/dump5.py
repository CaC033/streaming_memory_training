
import torch, json, numpy as np, sys
OB="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
Q={}
for line in open(OB+'data/lvb_full_stream.jsonl'):
    d=json.loads(line); Q[d['id']]=d
V5=['f8DKD78BrQA','ihfjEFGdZdc','k2FIFQIYBvA','oZEVgDXJwCc','S8vPx-u9p_A']
out={}
for v in V5:
    o=torch.load(OB+f'results/lvb_kvcodec/{v}.pt',map_location='cpu',mmap=True,weights_only=False)
    kind=o['kind'].numpy(); chk=o['chk'].numpy(); cnt=o['cnt'].numpy(); score=o['score'].float().numpy(); evk=o['evk'].numpy(); isv=o['isv'].numpy()
    nC=int(o['nchunks']); st=(kind==1)|(kind==4)
    per_sec=np.bincount(chk[st],minlength=nC)
    sc_st=score[st]; 
    rank=np.zeros(len(kind)); rank[st]=(np.argsort(np.argsort(sc_st))+0.5)/st.sum()
    V=dict(nC=nC, kinds={int(t):int((kind==t).sum()) for t in (0,1,2,4)}, per_sec_mean=float(per_sec.mean()), per_sec_zero=float((per_sec==0).mean()),
           cnt_mean=float(cnt[st].mean()), cnt_share_gt1=float((cnt[st]>1).mean()), store_score_min=float(sc_st.min()), qs=[])
    for q in o['questions']:
        d=Q[q['id']]; ea,eb=d.get('ev_a'),d.get('ev_b')
        if ea is None: continue
        ea,eb=sorted([float(ea),float(eb)])
        secs=np.arange(int(np.floor(ea)), int(np.floor(eb))+1) if eb-ea<1 else np.arange(int(np.floor(ea)), int(np.ceil(eb)))
        secs=secs[(secs>=0)&(secs<nC)]
        m=np.isin(chk,secs)
        ms=m&st; mr=m&(kind==2)
        # +-30 s neighbourhood
        nb=np.isin(chk,np.arange(max(0,secs.min()-30) if len(secs) else 0, (secs.max()+31) if len(secs) else 0))&st
        V['qs'].append(dict(id=q['id'],nsec=int(len(secs)),n_store=int(ms.sum()),n_recent=int(mr.sum()),secs_with_entry=int(len(np.unique(chk[ms]))),
            cnt_mean=float(cnt[ms].mean()) if ms.any() else None, cnt_max=int(cnt[ms].max()) if ms.any() else None, tokens_repr=int(cnt[ms].sum()),
            score_rank_med=float(np.median(rank[ms])) if ms.any() else None, per_sec=[int(per_sec[s]) for s in secs[:400]],
            nb_per_sec=float(nb.sum()/max(1,len(np.unique(np.clip(np.arange(secs.min()-30,secs.max()+31),0,nC-1))))) if len(secs) else None,
            evict_lag_med=float(np.median(evk[ms]-chk[ms])) if ms.any() else None))
    out[v]=V; del o
json.dump(out,open(OB+'analysis_lost/dump5.json','w'))
print(json.dumps({v:{k:out[v][k] for k in ('nC','kinds','per_sec_mean','per_sec_zero','cnt_mean','cnt_share_gt1')} for v in out}))
import glob
z=np.load(OB+'results/r29/att/f8DKD78BrQA.npz',allow_pickle=True); print({k:(z[k].shape,z[k].dtype) for k in list(z.keys())[:20]})

