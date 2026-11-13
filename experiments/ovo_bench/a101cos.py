# ovo-101: analysis_ovo94/answer_in_segment/a94_cos.py with the input / output paths as arguments (logic unchanged)

import numpy as np, json, pandas as pd, os
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
OD=B+'/results/r101'; os.makedirs(OD,exist_ok=True)
Q={}
for l in open(B+'/data/lvb_full_stream.jsonl'):
    d=json.loads(l); Q[int(d['id'])]=d
perq=pd.read_csv(B+'/results/r65/an65_perq.csv')
idc=[c for c in perq.columns if c.lower() in ('id','qid')][0]
G={int(r[idc]):('strict' if r['strict'] else 'reverse' if r['reverse'] else 'bothright' if r['bothright'] else 'bothwrong') for _,r in perq.iterrows()}
vids=json.load(open(B+'/data/qsel51.json'))['videos']
def nrm(x): x=np.asarray(x,np.float32); return x/np.linalg.norm(x,axis=-1,keepdims=True)
import sys; SRC=sys.argv[1] if len(sys.argv)>1 else 'results/r101/r83v'; OUTN=sys.argv[2] if len(sys.argv)>2 else 'cos_perq_2b.csv'
D={v:dict(np.load(f'{B}/{SRC}/v/{v}.npz')) for v in vids}
OTH={}
for v in vids:
    d=D[v]
    for i,q in enumerate(d['oth_qids']): OTH[int(q)]=(v,nrm(d['oth2'][i]))
TALL={v:nrm(D[v]['tile']) for v in vids}
rows=[]
for v in vids:
    d=D[v]; T=TALL[v]; S=nrm(d['sec']); tl=d['tiles']
    for i,q in enumerate(d['qids']):
        q=int(q); gt=int(Q[q]['gt']); O=nrm(d['tqo'][i]); tq=nrm(d['tq'][i])
        ea,eb=float(Q[q]['ev_a']),float(Q[q]['ev_b'])
        def M(vec):
            s=vec@O.T; w=np.delete(s,gt,axis=-1)
            return s[...,gt]-w.max(-1), s[...,gt]-w.mean(-1), (s.argmax(-1)==gt).astype(float)
        r=dict(qid=q,video=v,task=Q[q]['task'],grp=G.get(q,'na'),ev_len=eb-ea,ev_a=ea,ev_b=eb,gt=gt,nT=len(tl))
        for k in ('own2','own1','ctrl2'):
            a,b,c=M(nrm(d[k][i])); r[k+'_mx'],r[k+'_mn'],r[k+'_top']=float(a),float(b),float(c)
        if q in OTH:
            a,b,c=M(OTH[q][1]); r['oth_mx'],r['oth_mn'],r['oth_top']=float(a),float(b),float(c)
        s0,s1=d['own'][i]; a,b,c=M(nrm(S[s0:s1].mean(0))); r['secmean_mx'],r['secmean_mn'],r['secmean_top']=float(a),float(b),float(c)
        ov=np.clip(np.minimum(tl[:,1],eb)-np.maximum(tl[:,0],ea),0,None)
        hit=(tl[:,0]<=eb)&(tl[:,1]>ea)
        if not hit.any(): hit=np.zeros(len(tl),bool); hit[int(np.argmin(np.abs(tl.mean(1)-(ea+eb)/2)))]=True
        r['hit_fallback']=int(not ((tl[:,0]<=eb)&(tl[:,1]>ea)).any()); far=(tl[:,1]<ea-30)|(tl[:,0]>eb+30)
        amx,amn,atop=M(T)
        bi=int(np.argmax(np.where(hit,ov+1e-6,-1)))
        r['tbest_mx'],r['tbest_mn'],r['tbest_top']=float(amx[bi]),float(amn[bi]),float(atop[bi])
        r['thit_mx']=float(amx[hit].mean()); r['thit_mn']=float(amn[hit].mean()); r['thit_top']=float(atop[hit].mean()); r['thit_max_mx']=float(amx[hit].max()); r['nhit']=int(hit.sum())
        r['tfar_mx']=float(amx[far].mean()) if far.any() else np.nan; r['tfar_mn']=float(amn[far].mean()) if far.any() else np.nan; r['tfar_top']=float(atop[far].mean()) if far.any() else np.nan
        r['tbest_pct']=float((amx<amx[bi]).mean())   # rank of best-overlap tile among all tiles of the video (by answer margin)
        # other videos' tiles: mean margin
        OT=np.concatenate([TALL[u] for u in vids if u!=v]); omx,omn,otop=M(OT)
        r['toth_mx'],r['toth_mn'],r['toth_top']=float(omx.mean()),float(omn.mean()),float(otop.mean())
        # whole-video tile mean (one coarse summary vector)
        a,b,c=M(nrm(T.mean(0))); r['tvid_mx'],r['tvid_mn'],r['tvid_top']=float(a),float(b),float(c)
        # question-only retrieval: rank of best-overlap tile by cos(tile,question), and by cos(tile, mean(question+option))
        sq=T@tq; r['qret_rank']=int((sq>sq[bi]).sum())+1; r['qret_hit1']=int(hit[int(np.argmax(sq))])
        so=T@nrm(O.mean(0)); r['oret_rank']=int((so>so[bi]).sum())+1
        r['qret_cos_spread']=float(sq.std()); r['qret_cos_mean']=float(sq.mean())
        rows.append(r)
df=pd.DataFrame(rows); df.to_csv(OD+'/'+OUTN,index=False)
print(df.shape, df.grp.value_counts().to_dict())
