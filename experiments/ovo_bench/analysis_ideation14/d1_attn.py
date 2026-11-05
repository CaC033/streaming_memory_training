# answer-time attention (r29, 5 videos, store A): does attention in difficulty-1 questions go to entries that all questions attend to,
# or to high later-use (retention score) entries? zero GPU
import os; exec(open('d1_common.py').read())
rows=[]
for f in sorted(glob.glob(OB+'/results/r29/att/*.npz')):
    z=np.load(f,allow_pickle=True); v=os.path.basename(f)[:-4]
    A=z['A'].astype(np.float64).mean(axis=(1,2))   # q x 8192, mean over layers and heads
    kind=z['kind']; chk=z['chk']; score=z['score'].astype(float); cnt=z['cnt']
    if v==os.path.basename(sorted(glob.glob(OB+'/results/r29/att/*.npz'))[0])[:-4]: P('kind values',collections.Counter(kind.tolist()),'A row sums',A.sum(1)[:3])
    store=(kind==kind.max()) if False else np.ones(len(kind),bool)
    nq=A.shape[0]
    for j in range(nq):
        qid=int(z['qid'][j]); q=Q.get(qid); 
        a=A[j]/A[j].sum()
        oth=np.delete(A,j,0); oth=(oth/oth.sum(1,keepdims=True)).mean(0)
        top_oth=oth>=np.quantile(oth,0.9)          # entries all other questions attend to (top 10%)
        top_sc=score>=np.quantile(score,0.9)        # top 10% retention / later-use score
        ev=np.zeros(len(a),bool)
        if q and q.get('ev_a') is not None: ev=(chk>=int(q['ev_a']))&(chk<=int(q['ev_b']))
        from math import isnan
        rho=np.corrcoef(np.argsort(np.argsort(a)),np.argsort(np.argsort(score)))[0,1]
        rows.append(dict(v=v,id=qid,bk=BK.get(qid),correct=int(z['pred'][j]==z['gt'][j]),sh_oth=a[top_oth].sum(),sh_sc=a[top_sc].sum(),sh_ev=a[ev].sum(),nev=int(ev.sum()),rho=rho,
            ent=float(-(a*np.log(a+1e-12)).sum()/np.log(len(a)))))
P('questions',len(rows),collections.Counter(r['bk'] for r in rows))
for key in ('sh_oth','sh_sc','sh_ev','rho','ent'):
    for g in ('D1','A_right','D2'):
        x=[r[key] for r in rows if r['bk']==g and (key!='sh_ev' or r['nev']>0)]
        P('%-7s %-8s n=%2d mean %.3f median %.3f'%(key,g,len(x),mean(x),np.median(x) if x else np.nan))
    U=[(r['v'],(1 if r['bk']=='D1' else 0, r[key])) for r in rows if r['bk'] in ('D1','A_right') and (key!='sh_ev' or r['nev']>0)]
    P('   D1 - A_right',f1(vboot(U,lambda xs: mean([v for g,v in xs if g==1])-mean([v for g,v in xs if g==0]))))
P('share expected for a random 10%% of entries: 0.100')
