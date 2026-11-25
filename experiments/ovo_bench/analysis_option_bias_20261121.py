import os
import json,glob,collections,numpy as np,sys
def load(pat):
    Q={}
    for f in glob.glob(pat):
        for l in open(f):
            x=json.loads(l)
            if x.get('kind')=='q': Q[x['id']]=x
    return Q
def run(Q,K,grp):
    ids=sorted(Q); vid=np.array([Q[i]['video'] for i in ids]); n=np.array([Q[i].get('n_opt',4) for i in ids]); gt=np.array([Q[i]['gt'] for i in ids]); tr=np.array([Q[i].get(grp,'all') for i in ids])
    for k in K:
        S=np.array([ (Q[i]['lg'][k+'@o0'][:Q[i].get('n_opt',4)]+[np.nan]*5)[:5] for i in ids],float)
        C=S-np.nanmean(S,1,keepdims=True)         # centred letter scores
        acc=(np.nanargmax(S,1)==gt); cal=np.zeros(len(ids),bool)
        for j in range(len(ids)):                  # leave-one-video-out per-letter offset, same track and same option count
            m=(vid!=vid[j])&(tr==tr[j])&(n==n[j]); off=np.nanmean(C[m],0)
            cal[j]=np.nanargmax(S[j]-off)==gt[j]
        pa=np.mean(np.nanargmax(S,1)==0); pc=np.mean([np.nanargmax(S[j]-np.nanmean(C[(vid!=vid[j])&(tr==tr[j])&(n==n[j])],0))==0 for j in range(len(ids))])
        line=f'{k:14s} 原始 {acc.sum():4d}  去偏后 {cal.sum():4d}   选A {100*pa:.0f}% -> {100*pc:.0f}%'
        for t in sorted(set(tr)):
            mm=tr==t; line+=f' | {t}: {acc[mm].sum()}->{cal[mm].sum()}/{mm.sum()}'
        print(line)
B=os.environ.get('SMT_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT') + '/experiments/ovo_bench/results'
QV=load(B+'/r153/vmme/*.jsonl')
for f in glob.glob(B+'/r153/vmme_b/*.jsonl'):
    for l in open(f):
        x=json.loads(l)
        if x.get('kind')=='q': QV[x['id']]['lg'].update(x['lg'])
gtA=collections.Counter((QV[i]['track'],QV[i]['gt']==0) for i in QV); print('gt=A share', {t: round(gtA[(t,True)]/(gtA[(t,True)]+gtA[(t,False)]),3) for t in ('long','medium','short')})
print('== Video-MME full'); run(QV,['full','Brec','Brand','r0','g0.2:X:P:own'],'track')
Q=load(B+'/r149/lvb/*.jsonl'); print('== LVBench (ovo-149) 题数',len(Q))
if Q:
    ks=sorted({k[:-3] for x in Q.values() for k in x['lg'] if k.endswith('@o0')}); print('keys',ks); run(Q,ks,'none')
