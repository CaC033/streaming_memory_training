
import numpy as np, csv, os
P={}
for r in csv.DictReader(open('analysis_ideation15/pooled_perq.csv')): P[int(r['id'])]=r
Z={}
for i in P:
    f=f'results/r40_pooled/npz/{i}_full.npz'
    if os.path.exists(f):
        z=np.load(f); Z[i]={k:z[k].astype(np.float64) for k in ('resF','resC','resO','resQ')}
byv={}
for i in Z: byv.setdefault(P[i]['video'],[]).append(i)
rng=np.random.default_rng(0)
o=open('analysis_ideation15/resid_evdir.csv','w'); w=csv.writer(o); w.writerow(['id','layer','cos_own','coef_own','cos_shuf','coef_shuf','cos_O_own'])
for i in Z:
    others=[j for j in byv[P[i]['video']] if j!=i]
    if not others: continue
    j=rng.choice(others)
    for L in [11,15,19,23,27,31]:
        F,C,O,Q=[Z[i][k][L] for k in ('resF','resC','resO','resQ')]
        e=C-O; e2=Z[j]['resC'][L]-Z[j]['resO'][L]; y=F-Q
        cs=lambda a,b: float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
        w.writerow([i,L,cs(y,e),float(y@e/(e@e)),cs(y,e2),float(y@e2/(e2@e2)),cs(O-Q,e)])
o.close(); print('ok')
