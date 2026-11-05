import json,glob,os,collections,numpy as np,sys
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'; OB=E+'/ovo_bench'
rng=np.random.default_rng(14); NB=2000
er={r['id']:r for r in json.load(open(OB+'/analysis_ideation12/err_rows.json'))}
def bk(r):
    if r['A']==1: return 'A_right'
    if r['stable']==0: return 'noise'
    if r['F']==1: return 'lost'
    if r.get('EV') is None: return 'unk'
    return 'D1' if r['EV']==1 else 'D2'
BK={i:bk(r) for i,r in er.items()}
Q={}
for l in open(OB+'/data/lvb_full_stream.jsonl'):
    q=json.loads(l); Q[q['id']]=q
def vboot(units, stat, B=NB):
    vids=sorted(set(u[0] for u in units)); by=collections.defaultdict(list)
    for v,x in units: by[v].append(x)
    est=stat([x for v,x in units]); bs=[]
    for _ in range(B):
        pick=rng.choice(len(vids),len(vids)); bs.append(stat([x for j in pick for x in by[vids[j]]]))
    lo,hi=np.nanpercentile(bs,[2.5,97.5]); return est,lo,hi
def auroc(pos,neg):
    pos=np.asarray(pos,float);neg=np.asarray(neg,float)
    if len(pos)==0 or len(neg)==0: return np.nan
    return float((pos[:,None]>neg[None,:]).mean()+0.5*(pos[:,None]==neg[None,:]).mean())
mean=lambda v: float(np.mean(v)) if len(v) else np.nan
f1=lambda t:'%+.3f [%+.3f, %+.3f]'%tuple(t)
def P(*a): print(' '.join(str(x) for x in a)); sys.stdout.flush()
