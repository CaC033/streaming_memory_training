
import numpy as np, csv, os, glob, json
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
def boot(by, fn, nb=2000, seed=0):
    vs=list(by); rng=np.random.default_rng(seed); est=fn([x for v in vs for x in by[v]]); bs=[]
    for _ in range(nb):
        s=rng.choice(len(vs),len(vs)); bs.append(fn([x for j in s for x in by[vs[j]]]))
    bs=np.array(bs,float); return est,np.nanpercentile(bs,2.5),np.nanpercentile(bs,97.5)
def F(t,p=3): return f'{t[0]:.{p}f} [{t[1]:.{p}f}, {t[2]:.{p}f}]'
def mix(Fv,C,T):
    if np.linalg.norm(Fv-C)<1e-6 or np.linalg.norm(T-Fv)<1e-6: return (np.nan,np.nan,np.nan)
    d=T-Fv; g=float((C-Fv)@d/(d@d)); g=min(1.0,max(0.0,g))
    return g, float(np.linalg.norm(Fv+g*d-C)/np.linalg.norm(Fv-C)), float((C-Fv)@d/np.linalg.norm(C-Fv)/np.linalg.norm(d))
def fixed(Fv,C,T,g):
    if np.linalg.norm(Fv-C)<1e-6: return np.nan
    return float(np.linalg.norm(Fv+g*(T-Fv)-C)/np.linalg.norm(Fv-C))
out=[]
# Part 1: r40 pooled full KV (F), clip (C), other-video clip (O), question only (Q); last-position residual entering layer L
P={int(r['id']):r for r in csv.DictReader(open(f'{B}/analysis_ideation15/pooled_perq.csv'))}
Z={}
for i,r in P.items():
    f=f'{B}/results/r40_pooled/npz/{i}_full.npz'
    if os.path.exists(f):
        z=np.load(f); Z[i]={k:z[k].astype(np.float64) for k in ('resF','resC','resO','resQ')}
byv={}
for i in Z: byv.setdefault(P[i]['video'],[]).append(i)
rng=np.random.default_rng(0)
REC={}
for i in Z:
    oth=[j for j in byv[P[i]['video']] if j!=i]
    if not oth: continue
    j=int(rng.choice(oth)); rec=dict(grp=P[i]['grp'])
    rec['degen']=int(any(np.linalg.norm(Z[i]['resF'][L-1]-Z[i]['resC'][L-1])<1e-6 for L in (11,15,19,23)))
    for L in (11,15,19,23):
        Fv,C,O,Q=[Z[i][k][L-1] for k in ('resF','resC','resO','resQ')]   # residual entering layer L = output of layer L-1
        Qx=Z[j]['resQ'][L-1]
        rec[L]=dict(own=mix(Fv,C,Q), oth=mix(Fv,C,Qx), f3=fixed(Fv,C,Q,0.3), f3x=fixed(Fv,C,Qx,0.3), cosCQ_FQ=(float(np.linalg.norm(C-Q)), float(np.linalg.norm(Fv-Q)), float(np.linalg.norm(Fv-C))))
    REC.setdefault(P[i]['video'],[]).append(rec)
out.append(f'degenerate (F == C) records: {sum(r["degen"] for xs in REC.values() for r in xs)}')
out.append(f'Part 1 (r40 pooled, {sum(len(v) for v in REC.values())} q, {len(REC)} videos). Mixing the full-KV residual toward the question-only residual: h = F + g (Q - F); best g in [0,1] and remaining distance to the clip residual |h - C| / |F - C| (1 = no help).')
for g in ('D1','right'):
    S={v:[r for r in xs if r['grp']==g] for v,xs in REC.items() if any(r['grp']==g for r in xs)}
    n=sum(len(x) for x in S.values())
    for L in (11,15,19,23):
        out.append(f'  {g} n={n} entering L{L}: best g own Q {F(boot(S,lambda xs: float(np.nanmean([r[L]["own"][0] for r in xs]))))}; remaining distance own Q {F(boot(S,lambda xs: float(np.nanmean([r[L]["own"][1] for r in xs]))))}; other-question Q {F(boot(S,lambda xs: float(np.nanmean([r[L]["oth"][1] for r in xs]))))}; own - other {F(boot(S,lambda xs: float(np.nanmean([r[L]["own"][1]-r[L]["oth"][1] for r in xs]))))}; fixed g=0.3 own {F(boot(S,lambda xs: float(np.nanmean([r[L]["f3"] for r in xs]))))}; |C-Q|/|F-Q| {F(boot(S,lambda xs: float(np.nanmean([r[L]["cosCQ_FQ"][0]/r[L]["cosCQ_FQ"][1] for r in xs]))))}')
# Part 2: r44 dose; residual at layers 15,19,23 (index 0,1,2) per condition
R={}
names=None
meta={}
for f in glob.glob(f'{B}/results/r44/v_*.jsonl'):
    for l in open(f):
        x=json.loads(l)
        if 'id' in x: meta[int(x['id'])]=(x['video'],x['grp'])
for f in glob.glob(f'{B}/results/r44/npz/*.npz'):
    i=int(os.path.basename(f)[:-4]);
    if i not in meta: continue
    z=np.load(f); cn=[str(c) for c in z['cond']]; res=z['res'].astype(np.float64)
    if names is None: names=cn
    v,g=meta[i]; ix={c:k for k,c in enumerate(cn)}
    C=res[ix['C']] if 'C' in ix else res[ix['clip']]; Q=res[ix['Q']] if 'Q' in ix else res[ix['question']]
    rec=dict(grp=g)
    for T in ('same64','shuf64','other64','black64'):
        if T not in ix: continue
        rec[T]={}
        for li,L in enumerate((15,19,23)):
            Fv=res[ix[T]][li]; rec[T][L]=(mix(Fv,C[li],Q[li]), float((Fv-C[li])@(Q[li]-C[li])/np.linalg.norm(Fv-C[li])/np.linalg.norm(Q[li]-C[li])))
    R.setdefault(v,[]).append(rec)
out.append(f'\nPart 2 (ovo-44 residuals; conditions: {names}). For k=64 added content: best g toward question-only residual, remaining distance to clip residual, and cosine between the displacement (added - clip) and (question-only - clip).')
for g in ('D1','ctl'):
    S={v:[r for r in xs if r['grp']==g] for v,xs in R.items() if any(r['grp']==g for r in xs)}
    for T in ('same64','other64','black64'):
        for L in (15,19,23):
            out.append(f'  {g} {T} L{L}: best g {F(boot(S,lambda xs: float(np.nanmean([r[T][L][0][0] for r in xs if T in r]))))}; remaining {F(boot(S,lambda xs: float(np.nanmean([r[T][L][0][1] for r in xs if T in r]))))}; cos(displacement, Q - C) {F(boot(S,lambda xs: float(np.nanmean([r[T][L][1] for r in xs if T in r]))))}')
    for L in (15,19,23):
        out.append(f'  {g} same64 - other64 remaining distance L{L}: {F(boot(S,lambda xs: float(np.nanmean([r["same64"][L][0][1]-r["other64"][L][0][1] for r in xs]))))}')
open(f'{B}/analysis_ideation16/resid16_out.txt','w').write('\n'.join(out)+'\n'); print('\n'.join(out))

