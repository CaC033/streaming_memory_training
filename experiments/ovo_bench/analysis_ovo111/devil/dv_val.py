
import json, glob, os, numpy as np, collections, math
from math import comb
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R=f'{B}/results/r111/train'
def load(d):
    rows=[json.loads(l) for f in sorted(glob.glob(f'{R}/{d}/*.jsonl')) for l in open(f)]
    return {(r['target'],r['id']):r for r in rows if r['kind']=='q'}, {r['target']:r for r in rows if r['kind']=='stream'}
D={d:load(d) for d in ('val_step50','val_step100','val_step150','diag_step100','diag_step150')}
ids=sorted(D['val_step150'][0]); print('nq',len(ids))
def rt(Q,k): return np.array([float(np.argmax(Q[i]['lg'][k])==Q[i]['gt']) for i in ids])
def mg(Q,k):
    o=[]
    for i in ids:
        l=np.array(Q[i]['lg'][k]); g=Q[i]['gt']; o.append(l[g]-np.max(np.delete(l,g)))
    return np.array(o)
vid=np.array([i[0] for i in ids])
qid=[i[1] for i in ids]; cq=collections.Counter(qid); dup=[q for q,n in cq.items() if n>1]; print('unique q ids',len(cq),'ids in >1 stream',len(dup),'rows',sum(cq[q] for q in dup))
V_=D['val_step150'][0]; print('dup rows is_target', collections.Counter((V_[i]['is_target'],V_[i]['stem']==V_[i]['target']) for i in ids if cq[i[1]]>1)); print('all rows is_target',collections.Counter(V_[i]['is_target'] for i in ids))
def signp(a,b):  # two-sided exact binomial on discordant pairs
    n=a+b; k=min(a,b)
    if n==0: return 1.0
    return min(1.0, 2*sum(comb(n,j) for j in range(k+1))/2**n)
print('GPU', {d:sorted(collections.Counter(s['gpu'] for s in D[d][1].values()).items()) for d in D})
print('none identical across ckpts', {d: all(D[d][0][i]['lg']['none_2048']==D['val_step150'][0][i]['lg']['none_2048'] for i in ids) for d in D})
V,G=D['val_step150'][0],D['diag_step150'][0]; qo=rt(V,'qonly')
print('qonly val==diag', all(V[i]['lg']['qonly']==G[i]['lg']['qonly'] for i in ids))
print('\n## V1 cross-job: same checkpoint 150, val job vs diag job')
for b in ('2048','8192'):
    for p in ('','del_'):
        for r_ in ('none','own','other'):
            k=f'{p}{r_}_{b}'; a,c=rt(V,k),rt(G,k); same=sum(V[i]['lg'][k]==G[i]['lg'][k] for i in ids)
            print(k,'val',int(a.sum()),'diag',int(c.sum()),'correctness differs',int((a!=c).sum()),'logits identical',same)
print('\n## V2 hard subset own-other (hard = qonly wrong & none wrong, same budget/condition), discordant counts, exact sign p')
for d in ('val_step50','val_step100','val_step150','diag_step100','diag_step150'):
    Q=D[d][0]
    for b in ('2048','8192'):
        for p in ('','del_'):
            n_,o_,x_=rt(Q,f'{p}none_{b}'),rt(Q,f'{p}own_{b}'),rt(Q,f'{p}other_{b}'); m=(qo==0)&(n_==0)
            a=int(((o_==1)&(x_==0)&m).sum()); c=int(((o_==0)&(x_==1)&m).sum())
            mm=~m; a2=int(((o_==1)&(x_==0)&mm).sum()); c2=int(((o_==0)&(x_==1)&mm).sum())
            print(d,b,p or 'keep','hard n',int(m.sum()),'own-only',a,'other-only',c,'diff',a-c,'p=%.3f'%signp(a,c),'| non-hard own-only',a2,'other-only',c2,'diff',a2-c2,'| all diff',int((o_-x_).sum()))
print('\n## V2b mixed-job: own from val job vs other from diag job (and reverse), hard subset by val none')
for b in ('2048','8192'):
    for p in ('','del_'):
        n_=rt(V,f'{p}none_{b}'); m=(qo==0)&(n_==0)
        print(b,p or 'keep','ownV-otherV',int((rt(V,f'{p}own_{b}')-rt(V,f'{p}other_{b}'))[m].sum()),'ownV-otherD',int((rt(V,f'{p}own_{b}')-rt(G,f'{p}other_{b}'))[m].sum()),'ownD-otherV',int((rt(G,f'{p}own_{b}')-rt(V,f'{p}other_{b}'))[m].sum()),'ownV-ownD',int((rt(V,f'{p}own_{b}')-rt(G,f'{p}own_{b}'))[m].sum()),'otherV-otherD',int((rt(V,f'{p}other_{b}')-rt(G,f'{p}other_{b}'))[m].sum()))
print('\n## V3 diag150 placebo reads on hard subset (selection by diag none)')
for b in ('2048','8192'):
    for p in ('','del_'):
        R_={r_:rt(G,f'{p}{r_}_{b}') for r_ in ('none','own','other','mean','zero')}; m=(qo==0)&(R_['none']==0)
        s=' '.join(f'{r_}={int(R_[r_][m].sum())}' for r_ in R_); 
        def dd(x,y): a=int(((R_[x]==1)&(R_[y]==0)&m).sum()); c=int(((R_[x]==0)&(R_[y]==1)&m).sum()); return f'{x}-{y} {a-c:+d} ({a}/{c},p={signp(a,c):.2f})'
        print(b,p or 'keep','n',int(m.sum()),s,'|',dd('own','other'),dd('own','mean'),dd('mean','other'),dd('other','zero'),dd('mean','zero'))
        print('   all 250:',' '.join(f'{r_}={int(R_[r_].sum())}' for r_ in R_), dd('mean','other').replace('(','[all? no]('))
print('\n## V5 per-stream own-other on hard subset, val150 2K keep and del')
for p in ('','del_'):
    n_,o_,x_=rt(V,f'{p}none_2048'),rt(V,f'{p}own_2048'),rt(V,f'{p}other_2048'); m=(qo==0)&(n_==0); d=(o_-x_)*m
    per={v:int(d[vid==v].sum()) for v in sorted(set(vid))}; print(p or 'keep', 'per-stream nonzero', {k:v for k,v in per.items() if v}, 'total',int(d.sum()),'LOSO range',min(int(d.sum())-x for x in per.values()),max(int(d.sum())-x for x in per.values()))
print('\n## V6 letter prior (val150 + diag150, 2K keep)')
nopt=collections.Counter(len(V[i]['lg']['none_2048']) for i in ids); print('n options', nopt)
gt=np.array([V[i]['gt'] for i in ids]); print('gt letter dist', np.bincount(gt,minlength=5))
for k,Q in (('qonly',V),('none_2048',V),('own_2048',V),('other_2048',V),('mean_2048',G),('zero_2048',G),('none_8192',V),('own_8192',V),('other_8192',V)):
    pr=np.array([int(np.argmax(Q[i]['lg'][k])) for i in ids]); P=[np.exp(np.array(Q[i]['lg'][k])-max(Q[i]['lg'][k])) for i in ids]; P=[p/p.sum() for p in P]
    print(k,'pred dist',np.bincount(pr,minlength=4),'right',int((pr==gt).sum()),'mean max prob %.3f'%np.mean([p.max() for p in P]),'mean p(gt) %.3f'%np.mean([p[g] for p,g in zip(P,gt)]))
# constant per-letter shift (estimated leaving the question's own stream out) applied to none
ids4=[i for i in ids if len(V[i]['lg']['none_2048'])==4]; gt4=np.array([V[i]['gt'] for i in ids4]); vid4=np.array([i[0] for i in ids4])
for src,Q in (('own',V),('other',V),('mean',G)):
    for b in ('2048','8192'):
        Ln=np.array([V[i]['lg'][f'none_{b}'] for i in ids4]); Lr=np.array([Q[i]['lg'][f'{src}_{b}'] for i in ids4])
        def cen(L): return L-L.mean(1,keepdims=True)
        sh=cen(Lr)-cen(Ln); out=0
        for v in set(vid4):
            msk=vid4==v; s_=sh[~msk].mean(0); out+=int(((cen(Ln[msk])+s_).argmax(1)==gt4[msk]).sum())
        print(f'4-option q n={{len(ids4)}}: none_{b} + leave-stream-out mean letter shift ({src}-none):', out, 'vs none', int((Ln.argmax(1)==gt4).sum()),'vs read',int((Lr.argmax(1)==gt4).sum()), 'mean shift', np.round(sh.mean(0),3))
print('\n## V7 none margin of questions that flip none-wrong -> own-right (2K keep, val150)')
n_,o_,x_=rt(V,'none_2048'),rt(V,'own_2048'),rt(V,'other_2048'); mn=mg(V,'none_2048')
for nm,m in (('fix by own',(n_==0)&(o_==1)),('fix by other',(n_==0)&(x_==1)),('fix by own not other',(n_==0)&(o_==1)&(x_==0)),('fix by other not own',(n_==0)&(x_==1)&(o_==0)),('none wrong all',n_==0),('break by own',(n_==1)&(o_==0))):
    print(nm,int(m.sum()),'none margin median %.3f'%np.median(mn[m]) if m.any() else '', 'IQR', np.round(np.percentile(mn[m],[25,75]),3) if m.any() else '')
mo=mg(V,'own_2048')-mg(V,'none_2048'); mx=mg(V,'other_2048')-mg(V,'none_2048')
print('margin change own-none vs other-none: corr %.3f'%np.corrcoef(mo,mx)[0,1], 'mean own %.3f other %.3f'%(mo.mean(),mx.mean()), 'mean (own-other) %.3f'%(mo-mx).mean())
np.save(f'{B}/analysis_ovo111/devil/_tmp_ok.npy',np.zeros(1))

