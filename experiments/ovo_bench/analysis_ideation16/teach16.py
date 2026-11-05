
import numpy as np, csv
from scipy.stats import spearmanr
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
rows=[r for r in csv.DictReader(open(f'{B}/results/r40_pooled/an38_perq.csv'))]
D=[r for r in rows if r['g']=='D1run']; R=[r for r in rows if r['g']=='rightrun']
def arr(rs,k): return np.array([float(r[k]) if r[k] not in ('','nan') else np.nan for r in rs])
for nm,rs in (('D1run',D),('rightrun',R)):
    ra=arr(rs,'rec_attn_all'); mC=arr(rs,'mC'); mF=arr(rs,'mF'); ro=arr(rs,'rec_O_attn_all'); rs_=arr(rs,'rec_state_all')
    m=np.isfinite(ra)
    print(nm,'n',len(rs),'rec_attn quantiles 10/25/50/75/90',np.round(np.nanpercentile(ra,[10,25,50,75,90]),2),
      'frac>=0.8',round(np.mean(ra[m]>=0.8),3),'frac<0.5',round(np.mean(ra[m]<0.5),3),'frac<0.2',round(np.mean(ra[m]<0.2),3))
    print(nm,'rec_O quantiles',np.round(np.nanpercentile(ro,[10,50,90]),2),'rec_state q',np.round(np.nanpercentile(rs_,[10,50,90]),2))
    print(nm,'mC quantiles 10/25/50/75/90',np.round(np.nanpercentile(mC,[10,25,50,75,90]),2),'frac mC<0.5',round(np.mean(mC<0.5),3),'frac mC<1',round(np.mean(mC<1),3))
    if nm=='D1run': print('D1 spearman rec_attn vs mC',round(spearmanr(ra[m],mC[m])[0],3))
# option-rotation flips in the clip condition (ovo-44 long44.csv): teacher answer stability
L=list(csv.DictReader(open(f'{B}/results/r44/long44.csv')))
C=[r for r in L if r['cond']=='C']
for g in ('D1',):
    pass
grp={}
for r in C:
    lg=np.array([float(r[f'lg{i}']) for i in range(4)]); lr=np.array([float(r[f'lgR{i}']) for i in range(4)])
    gt=int(r['gt']); mar=lg[gt]-np.max(np.delete(lg,gt)); marR=lr[gt]-np.max(np.delete(lr,gt))
    p=np.exp(lg-lg.max()); p/=p.sum()
    grp.setdefault(r['grp'],[]).append((lg.argmax()!=lr.argmax(), mar, marR, p[gt], p.max()))
for g,v in grp.items():
    v=np.array(v,float)
    print('clip teacher',g,'n',len(v),'rotation flip',round(v[:,0].mean(),3),'margin median',round(np.median(v[:,1]),2),
          'rotated margin median',round(np.median(v[:,2]),2),'frac both margins>1',round(np.mean((v[:,1]>1)&(v[:,2]>1)),3),
          'p(gt) median',round(np.median(v[:,3]),3),'frac p(gt)>0.8',round(np.mean(v[:,3]>0.8),3))
print('conds',sorted(set(r['cond'] for r in L))[:30])

