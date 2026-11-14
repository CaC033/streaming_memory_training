
import json, glob, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
u=np.array([-0.935,-0.81,0.49,1.254]); u=u-u.mean(); u/=np.linalg.norm(u)
rows=[json.loads(l) for f in sorted(glob.glob(f'{B}/results/r111/train/diag_step150/*.jsonl')) for l in open(f)]
Q=[r for r in rows if r['kind']=='q' and len(r['lg']['none_2048'])==4]; G={r['target']:r['info']['2048']['G'] for r in rows if r['kind']=='stream'}
def cen(x): x=np.asarray(x,float); return x-x.mean()
for bud in ('2048','8192'):
  for k in ('own','other','zero'):
    pq=np.array([np.dot(cen(np.array(r['lg'][f'{k}_{bud}'])-np.array(r['lg'][f'none_{bud}'])),u) for r in Q]); g=np.array([G[r['target']] for r in Q])
    t=sorted(set(g)); per=[(gg,pq[g==gg].mean()) for gg in t]
    rk=lambda a: np.argsort(np.argsort(a)); rho=np.corrcoef(rk(g),rk(pq))[0,1]
    lo=pq[g<=np.median(g)].mean(); hi=pq[g>np.median(g)].mean()
    print(bud,k,'mean proj on LVBench bias dir %.3f'%pq.mean(),'rho(G) %.3f'%rho,'G<=med %.3f G>med %.3f'%(lo,hi),'G range',min(g),max(g),'median',np.median(g))

