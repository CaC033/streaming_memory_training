
import json, glob
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
meta={}
for l in open(f'{B}/data/lvb_full_stream.jsonl'):
    x=json.loads(l); meta[x['id']]=x
def load(d):
    Q={}
    for f in glob.glob(f'{B}/{d}/*.jsonl'):
        for l in open(f):
            x=json.loads(l)
            if x.get('kind')=='q': Q[x['id']]=x
    return Q
runs={'127':(load('results/r127/lvb'),{'只用细节库':'r0','B 加本视频片段':'g0.2:N:own','B 加别的视频片段':'g0.2:N:other'})}
try:
    R133=load('results/r133/eval/lvb') or load('results/r133/lvb')
except Exception: R133={}
am=lambda v:max(range(len(v)),key=lambda i:v[i])
def longest(i):
    o=meta[i]['options']; L=[len(s) for s in o]; m=max(L); return {j for j,l in enumerate(L) if l==m}
ids=sorted(runs['127'][0])
print('gt is longest option (ties count):', sum(meta[i]['gt'] in longest(i) for i in ids), '/', len(ids))
for r,(Q,keys) in runs.items():
    for name,k in keys.items():
        n=lg=okk=0; lg_ok=0; lg_wrong=0
        for i in ids:
            x=Q[i]
            for o in range(4):
                v=x['lg'].get(f'{k}@o{o}')
                if v is None: continue
                nopt=len(v); p=(am(v)+o)%nopt; n+=1; isl=p in longest(i); lg+=isl; c=p==x['gt']; okk+=c
        print(r,name,'answers',n,'picked longest option',lg,f'({lg/n:.1%})','correct',okk)
if R133:
    ks=sorted({k.split('@')[0] for x in R133.values() for k in x['lg']}); print('r133 keys',ks[:20])
