
import csv,numpy as np
from scipy.stats import spearmanr
S={int(r['id']):r for r in csv.DictReader(open('sim16_perq.csv'))}
L=list(csv.DictReader(open('../results/r44/long44.csv')))
def mar(r):
    lg=np.array([float(r[f'lg{i}']) for i in range(4)]); g=int(r['gt']); return lg[g]-np.max(np.delete(lg,g))
M={}
for r in L: M[(int(r['id']),r['cond'])]=(mar(r),r['grp'],float(r['m_add']) if r['m_add'] else np.nan)
for grp in ('D1','ctl'):
  for cond in ('same64','other64','shuf64'):
    xs=[];ys=[];ms=[]
    for (i,cnd),(m,g,ma) in M.items():
        if cnd!=cond or g!=grp or i not in S or (i,'C') not in M: continue
        xs.append(float(S[i]['auc_ev'])-float(S[i]['auc_pl'])); ys.append(m-M[(i,'C')][0]); ms.append(ma)
    xs,ys,ms=map(np.array,(xs,ys,ms))
    print(grp,cond,'n',len(xs),'spearman(evidence-specific competitor similarity, margin change)',round(spearmanr(xs,ys)[0],3),'spearman(sim, added-content mass)',round(spearmanr(xs,ms)[0],3))

