
import json, collections, numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
rng=np.random.default_rng(4)
rows=json.load(open(E+'/ovo_bench/analysis_ideation12/err_rows.json'))
Q={}
for l in open(E+'/ovo_bench/data/lvb_full_stream.jsonl'):
    d=json.loads(l); Q[d['id']]=d
D1=[r for r in rows if r['A']==0 and r['stable']==1 and r['F']==0 and r['EV']==1]
S113=[r for r in D1 if Q[r['id']]['ev_a']>=180]; S90=[r for r in S113 if r['nb'] and r['nb']>0]
def power(sub, delta, p0, harm, icc, nsim=200, B=300):
    vids=collections.defaultdict(list)
    for k,r in enumerate(sub): vids[r['video']].append(k)
    V=list(vids); n=len(sub); hits=0
    for _ in range(nsim):
        base=(rng.random(n)<p0).astype(int)
        a=delta*(1-icc)/icc; bb=(1-delta)*(1-icc)/icc; g=np.zeros(n)
        for v in V: g[vids[v]]=rng.beta(a,bb)
        # treatment: baseline-right items lose with prob harm; baseline-wrong gain with prob g + p0 (treatment has the same rerun noise)
        tr=np.where(base==1,(rng.random(n)>harm).astype(int),(rng.random(n)<np.minimum(1,g+p0)).astype(int))
        d=tr-base; bs=[d[[j for k in rng.choice(len(V),len(V)) for j in vids[V[k]]]].mean() for _ in range(B)]
        hits+=np.percentile(bs,2.5)>0
    return hits/nsim
print('n113',len(S113),'n90',len(S90))
for p0,harm,icc in [(0.07,0.10,0.1),(0.15,0.50,0.2),(0.25,0.50,0.3)]:
    for lab,sub in [('113',S113),('90',S90)]:
        res=[(dl,power(sub,dl,p0,harm,icc)) for dl in [0.06,0.09,0.12,0.15,0.18]]
        print(f'p0={p0} harm={harm} icc={icc} subset {lab}: '+' '.join(f'{d:.2f}:{p:.2f}' for d,p in res))

