
"""Round 16 premise checks (CPU, zero GPU), read-only on results/r40_pooled, r31/feat, r44.
Family 1a: are the full-KV attention-stealing seconds similar to the evidence (visual merger embeddings), D1 vs both-right?
Family 2a: are competitors 'typical' (along the video's common directions) more than the evidence?
Family 1b: clip-teacher stability (patch recovery distribution, clip margin, option-rotation flips)."""
import numpy as np, json, csv, os, sys
from scipy.stats import rankdata, spearmanr
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
QJ={}
for l in open(f'{B}/data/lvb_full_stream.jsonl'):
    x=json.loads(l); QJ[int(x['id'])]=x
rows=[r for r in csv.DictReader(open(f'{B}/results/r40_pooled/an38_perq.csv')) if r['g'] in ('D1run','rightrun')]
print('rows',len(rows),{g:sum(r['g']==g for r in rows) for g in ('D1run','rightrun')})
def auroc(s,y):
    y=y.astype(bool); n1,n0=y.sum(),(~y).sum()
    if n1==0 or n0==0: return np.nan
    r=rankdata(s); return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))
FE={}
def feat(v):
    if v not in FE:
        if len(FE)>3: FE.clear()
        e=np.load(f'{B}/results/r31/feat/{v}.npz')['mean'].astype(np.float32)
        mu=e.mean(0); ec=e-mu
        # top-8 principal directions of this video's centred embeddings
        U=np.linalg.svd(ec[::max(1,len(ec)//1500)],full_matrices=False)[2][:8]
        FE[v]=(e,ec,mu,U)
    return FE[v]
rng=np.random.default_rng(16)
out=[]; skipped=0
for r in rows:
    qid=int(r['id']); v=r['video']; x=QJ[qid]
    if x.get('ev_a') is None: skipped+=1; continue
    a,b=sorted([float(x['ev_a']),float(x['ev_b'])])
    fn=f'{B}/results/r40_pooled/npz/{qid}_full.npz'
    if not os.path.exists(fn): skipped+=1; continue
    z=np.load(fn)
    e,ec,mu,U=feat(v)
    nC=min(len(z['ntokF']),len(e))
    att=z['attF_mean'][[3,4,5]].astype(np.float32).mean((0,1))[:nC]   # layers 15/19/23, 16 heads; per-second mass
    attC=z['attC_mean'][[3,4,5]].astype(np.float32).mean((0,1))
    t=np.arange(nC); E=(t>=a)&(t<=b)
    if E.sum()==0 or E.sum()>600: skipped+=1; continue
    N=(t<a-8)|(t>b+8)
    L=int(E.sum())
    # placebo span: same length, >=60 s away from evidence, random position
    cand=[s for s in range(0,nC-L) if (s+L<a-60) or (s>b+60)]
    if not cand: skipped+=1; continue
    s0=int(rng.choice(cand)); P=(t>=s0)&(t<s0+L)
    Nn=N&~P
    ecu=ec[:nC]/ (np.linalg.norm(ec[:nC],axis=1,keepdims=True)+1e-6)
    cev=ec[:nC][E].mean(0); cev/=np.linalg.norm(cev)+1e-6
    cpl=ec[:nC][P].mean(0); cpl/=np.linalg.norm(cpl)+1e-6
    sim_ev=ecu@cev; sim_pl=ecu@cpl
    # typicality: share of centred energy on the video's top-8 directions; and raw cosine to video mean
    proj=(ec[:nC]@U.T); typ=(proj**2).sum(1)/((ec[:nC]**2).sum(1)+1e-6)
    eu=e[:nC]/(np.linalg.norm(e[:nC],axis=1,keepdims=True)+1e-6); cm=(eu@(mu/np.linalg.norm(mu)))
    idx=np.where(Nn)[0]
    k=32; top=idx[np.argsort(-att[idx])[:k]]; istop=np.isin(idx,top)
    rnd=rng.choice(idx,k,replace=False)
    rec=dict(id=qid,video=v,g=r['g'],L=L,
        auc_ev=auroc(sim_ev[idx],istop), auc_pl=auroc(sim_pl[idx],istop),
        rho_ev=spearmanr(att[idx],sim_ev[idx])[0], rho_pl=spearmanr(att[idx],sim_pl[idx])[0],
        simtop_ev=float(sim_ev[top].mean()), simrnd_ev=float(sim_ev[rnd].mean()), simtop_pl=float(sim_pl[top].mean()),
        typ_ev=float(typ[E].mean()), typ_top=float(typ[top].mean()), typ_all=float(typ[idx].mean()),
        cm_ev=float(cm[E].mean()), cm_top=float(cm[top].mean()), cm_all=float(cm[idx].mean()),
        auc_typ_top=auroc(typ[idx],istop),
        # does attention follow typicality across all non-evidence seconds?
        rho_typ=spearmanr(att[idx],typ[idx])[0],
        shF=float(att[E].sum()/att[:nC].sum()), shC=np.nan,
        topfrac_mass=float(att[top].sum()/att[:nC].sum()),
        rec_attn=float(r['rec_attn_all']) if r['rec_attn_all'] not in ('','nan') else np.nan,
        mC=float(r['mC']), mF=float(r['mF']))
    out.append(rec)
print('done',len(out),'skipped',skipped)
keys=list(out[0].keys())
with open('sim16_perq.csv','w') as f:
    w=csv.DictWriter(f,keys); w.writeheader(); [w.writerow(o) for o in out]
def boot(vals_by_vid, nb=2000):
    vids=list(vals_by_vid); est=np.nanmean(np.concatenate([vals_by_vid[v] for v in vids])); bs=[]
    for _ in range(nb):
        s=rng.choice(vids,len(vids)); bs.append(np.nanmean(np.concatenate([vals_by_vid[v] for v in s])))
    return est,np.nanpercentile(bs,2.5),np.nanpercentile(bs,97.5)
def grp(metric,g,fn=None):
    d={}
    for o in out:
        if o['g']!=g: continue
        val=o[metric] if fn is None else fn(o)
        d.setdefault(o['video'],[]).append(val)
    return {v:np.array(x,float) for v,x in d.items()}
def diffboot(fn, nb=2000):
    vids=sorted(set(o['video'] for o in out))
    def stat(vs):
        D=[fn(o) for v in vs for o in out if o['video']==v and o['g']=='D1run']
        R=[fn(o) for v in vs for o in out if o['video']==v and o['g']=='rightrun']
        return np.nanmean(D)-np.nanmean(R)
    est=stat(vids); bs=[stat(list(rng.choice(vids,len(vids)))) for _ in range(nb)]
    return est,np.nanpercentile(bs,2.5),np.nanpercentile(bs,97.5)
F=lambda t:f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'
M={'auc_ev':None,'auc_pl':None,'auc_ev-auc_pl':lambda o:o['auc_ev']-o['auc_pl'],'rho_ev':None,'rho_pl':None,
   'simtop_ev-simrnd_ev':lambda o:o['simtop_ev']-o['simrnd_ev'],'simtop_ev-simtop_pl':lambda o:o['simtop_ev']-o['simtop_pl'],
   'typ_ev':None,'typ_top':None,'typ_all':None,'typ_top-typ_ev':lambda o:o['typ_top']-o['typ_ev'],'typ_ev-typ_all':lambda o:o['typ_ev']-o['typ_all'],
   'cm_top-cm_ev':lambda o:o['cm_top']-o['cm_ev'],'auc_typ_top':None,'rho_typ':None,'topfrac_mass':None,'shF':None,'shC':None}
for name,fn in M.items():
    met=name if fn is None else None
    line=[name]
    for g in ('D1run','rightrun'):
        d=grp(met,g) if fn is None else grp(None,g,fn)
        line.append(f'{g} {F(boot(d))}')
    line.append('D1-right '+F(diffboot((lambda o,m=name:o[m]) if fn is None else fn)))
    print(' | '.join(line))
# per-question association within D1: does competitor-evidence similarity predict patch recovery or margin loss?
D=[o for o in out if o['g']=='D1run']
for a_,b_ in [('auc_ev','rec_attn'),('simtop_ev','mF'),('auc_ev','mF'),('typ_ev','mF'),('typ_top','mF')]:
    xa=np.array([o[a_] for o in D]); xb=np.array([o[b_] for o in D]); m=np.isfinite(xa)&np.isfinite(xb)
    print('D1 spearman',a_,b_,round(spearmanr(xa[m],xb[m])[0],3),'n',m.sum())
# AUROC of per-question features for D1 vs right
y=np.array([o['g']=='D1run' for o in out])
for f_ in ['auc_ev','simtop_ev','typ_ev','typ_top','cm_ev','topfrac_mass']:
    print('D1-vs-right AUROC',f_,round(auroc(np.array([o[f_] for o in out]),y),3))

