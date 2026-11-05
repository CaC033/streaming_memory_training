
import json, csv, re, random, math, ast, os, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
CAPD='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/lvb_cap'
QALL={}
for l in open(f'{B}/data/lvb_full_stream.jsonl'):
    x=json.loads(l); QALL[int(x['id'])]=x
STOP=set('the a an and or of to in on at for with from by is are was were be been being this that these those it its as into over under up down out off than then there their they them he she his her him you your we our i what which who whom whose when where why how does do did done have has had not no yes can could would should will shall may might must one two three four first second third video person people man woman men women some any all each other another more most less least very just only also both either neither about after before during while again while near left right front back top bottom side image scene shown show shows see seen appear appears appeared'.split())
def W(s):
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if (t not in STOP and (len(t)>=3 or t.isdigit()))]
CAP={}
def caps(v):
    if v in CAP: return CAP[v]
    f=f'{CAPD}/{v}.json'
    if not os.path.exists(f): CAP[v]=None; return None
    d=json.load(open(f)); c=d['captions']
    if isinstance(c,str): c=ast.literal_eval(c)
    CAP[v]=[set(W(s)) for s in c]; return CAP[v]
def cov(ow, cs):
    if not ow: return np.nan
    return sum(1 for t in set(ow) if t in cs)/len(set(ow))
def boot(vals_by_v, fn, nb=2000, seed=0):
    vs=list(vals_by_v); rng=np.random.default_rng(seed); est=fn([x for v in vs for x in vals_by_v[v]]); bs=[]
    for _ in range(nb):
        s=rng.choice(len(vs),len(vs)); xs=[x for j in s for x in vals_by_v[vs[j]]]
        try: bs.append(fn(xs))
        except Exception: bs.append(np.nan)
    bs=np.array(bs,float); return est, np.nanpercentile(bs,2.5), np.nanpercentile(bs,97.5)
def F(t,p=3): return f'{t[0]:.{p}f} [{t[1]:.{p}f}, {t[2]:.{p}f}]'
out=[]
# ---------- Part A: whole video, pooled 625 questions ----------
P=list(csv.DictReader(open(f'{B}/analysis_ideation15/pooled_perq.csv')))
A={}
nocap=0
for r in P:
    i=int(r['id']); v=r['video']; x=QALL[i]; cs=caps(v)
    if cs is None: nocap+=1; continue
    a,b=sorted([float(x['ev_a']),float(x['ev_b'])]); mid=(a+b)/2
    ev=[j for j in range(len(cs)) if 16*j+16>a-5 and 16*j<b+5]
    oth=[j for j in range(len(cs)) if abs(16*j+8-mid)>60 and j not in ev]
    if not ev or not oth: continue
    evset=set().union(*[cs[j] for j in ev])
    lgF=[float(r[f'lgF{k}']) for k in range(4)]; pf=int(np.argmax(lgF)); gt=int(r['gt'])
    lgC=[float(r[f'lgC{k}']) for k in range(4)]; lgQ=[float(r[f'lgQ{k}']) for k in range(4)]
    opts=[]
    for k,o in enumerate(x['options']):
        ow=W(o)
        if not ow: opts.append(None); continue
        nmen=sum(1 for j in oth if cov(ow,cs[j])>=0.5)
        opts.append(dict(k=k, ev=cov(ow,evset), nmen=nmen, any=nmen>0))
    A.setdefault(v,[]).append(dict(id=i,grp=r['grp'],gt=gt,pf=pf,pq=int(np.argmax(lgQ)),opts=opts,noth=len(oth)))
out.append(f'Part A (whole video, pooled_perq {len(P)} q, captions missing for {nocap}; usable {sum(len(z) for z in A.values())} q, {len(A)} videos)')
def sel(g): return {v:[q for q in qs if q['grp']==g] for v,qs in A.items() if any(q['grp']==g for q in qs)}
for g in ['D1','right']:
    S=sel(g)
    def rate_wrong(xs): 
        z=[o['any'] for q in xs for o in q['opts'] if o and o['k']!=q['gt']]; return float(np.mean(z))
    def rate_right(xs):
        z=[o['any'] for q in xs for o in q['opts'] if o and o['k']==q['gt']]; return float(np.mean(z))
    out.append(f'  {g}: n={sum(len(z) for z in S.values())}; wrong options mentioned in >=1 caption elsewhere (>60 s from evidence): {F(boot(S,rate_wrong))}; correct option: {F(boot(S,rate_right))}')
# D1: chosen wrong vs unchosen wrong (paired within question)
S=sel('D1')
def pdiff(xs, key='any'):
    d=[]
    for q in xs:
        if q['pf']==q['gt']: continue
        ch=q['opts'][q['pf']]; un=[o for o in q['opts'] if o and o['k'] not in (q['gt'],q['pf'])]
        if ch is None or not un: continue
        d.append(float(ch[key])-float(np.mean([o[key] for o in un])))
    return float(np.mean(d)) if d else np.nan
def npd(xs): return sum(1 for q in xs if q['pf']!=q['gt'] and q['opts'][q['pf']] is not None and any(o and o['k'] not in (q['gt'],q['pf']) for o in q['opts']))
out.append(f'  D1 full-KV chosen wrong option minus unchosen wrong options (mentioned elsewhere, 0/1), n={npd([q for z in S.values() for q in z])}: {F(boot(S,pdiff))}')
out.append(f'  same, number of other chunks mentioning: {F(boot(S,lambda xs: pdiff(xs,"nmen")),2)}')
# same paired diff but with the question-only pick as "chosen": control for prior
def pdiffQ(xs):
    d=[]
    for q in xs:
        if q['pq']==q['gt'] or q['pf']==q['gt']: continue
        ch=q['opts'][q['pq']]; un=[o for o in q['opts'] if o and o['k'] not in (q['gt'],q['pq'])]
        if ch is None or not un: continue
        d.append(float(ch['any'])-float(np.mean([o['any'] for o in un])))
    return float(np.mean(d)) if d else np.nan
out.append(f'  reference: question-only pick minus other wrong options (same indicator): {F(boot(S,pdiffQ))}')
def frac_pf_eq_pq(xs):
    z=[q['pf']==q['pq'] for q in xs if q['pf']!=q['gt']]; return float(np.mean(z))
out.append(f'  D1 full-KV wrong pick equals question-only pick: {F(boot(S,frac_pf_eq_pq))}')
# ---------- Part B: ovo-44 added content ----------
R44={}
import glob
for f in sorted(glob.glob(f'{B}/results/r44/v_*.jsonl')):
    for l in open(f):
        x=json.loads(l)
        if 'id' in x and 'cond' in x: R44.setdefault(x['video'],[]).append(x)
NC={v:rs[0]['nC'] for v,rs in R44.items()}
def clipks(x,nC):
    a,b=float(x['ev_a']),float(x['ev_b']); lo=max(0,int(math.floor(a-5))); hi=min(nC,int(math.ceil(b+5)))
    if hi-lo<4: hi=min(nC,lo+4); lo=max(0,hi-4)
    return list(range(lo,hi))
PICK={}
okpick=0
for v,rs in R44.items():
    nC=NC[v]; excl=set(k for x in rs for k in clipks(QALL[int(x['id'])],nC))
    blocks=[j for j in range(nC//16) if not any(k in excl for k in range(16*j,16*j+16))]
    rnd=random.Random('dose44:'+v); pick=rnd.sample(blocks,min(64,len(blocks))); PICK[v]=pick
    okpick+= int(len(pick)==int(rs[0]['npick']))
out.append(f'\nPart B (ovo-44 k=64; added-unit picks re-derived from dose44.py seed; npick matches stored value in {okpick}/{len(R44)} videos)')
Bq={}
for v,rs in R44.items():
    cs=caps(v)
    if cs is None: continue
    pick=PICK[v]; ownset=set().union(*[cs[j] for j in pick if j<len(cs)])
    for x in rs:
        i=int(x['id']); q=QALL[i]; d2=x['d2v']; cd=caps(d2)
        if cd is None: continue
        othset=set().union(*[cd[j] for j in pick if j<len(cd)])
        lc=np.array(x['cond']['clip']['lg'] if 'clip' in x['cond'] else x['cond']['C']['lg'])
        rec=dict(grp=x['grp'],gt=int(x['gt']))
        for T,cset in (('same',ownset),('shuf',ownset),('other',othset)):
            key=f'{T}64'
            if key not in x['cond']: continue
            lt=np.array(x['cond'][key]['lg']); dl=(lt-lt.mean())-(lc-lc.mean())
            men=[(cov(W(o),cset)>=0.5) if W(o) else None for o in q['options']]
            rec[T]=dict(dl=dl,men=men,pred=int(np.argmax(lt)))
        Bq.setdefault(v,[]).append(rec)
def content(T, grp, wrong_only):
    def fn(xs):
        d=[]
        for r in xs:
            if r['grp']!=grp or T not in r: continue
            z=r[T]; ks=[k for k in range(4) if z['men'][k] is not None and (not wrong_only or k!=r['gt'])]
            m=[z['dl'][k] for k in ks if z['men'][k]]; n=[z['dl'][k] for k in ks if not z['men'][k]]
            if m and n: d.append(np.mean(m)-np.mean(n))
        return float(np.mean(d)) if d else np.nan
    return fn
def cnt(T,grp,wrong_only):
    c=0
    for xs in Bq.values():
        for r in xs:
            if r['grp']!=grp or T not in r: continue
            z=r[T]; ks=[k for k in range(4) if z['men'][k] is not None and (not wrong_only or k!=r['gt'])]
            if any(z['men'][k] for k in ks) and any(not z['men'][k] for k in ks): c+=1
    return c
for grp in ['D1','ctl']:
    for wo in (True,False):
        for T in ('same','shuf','other'):
            out.append(f'  {grp} {"wrong options only" if wo else "all options"} {T}64: logit shift (vs clip, centred) of options mentioned in added captions minus not mentioned: {F(boot(Bq,content(T,grp,wo)),3)} (n={cnt(T,grp,wo)})')
def chosen_men(T):
    def fn(xs):
        d=[]
        for r in xs:
            if r['grp']!='D1' or T not in r: continue
            z=r[T]; p=z['pred']
            if p==r['gt'] or z['men'][p] is None: continue
            un=[z['men'][k] for k in range(4) if k not in (p,r['gt']) and z['men'][k] is not None]
            if not un: continue
            d.append(float(z['men'][p])-float(np.mean(un)))
        return float(np.mean(d)) if d else np.nan
    return fn
for T in ('same','other'):
    out.append(f'  D1 {T}64 wrong pick mentioned in added captions minus other wrong options: {F(boot(Bq,chosen_men(T)))}')
# ---------- Part C: difference-diary ceiling ----------
out.append('\nPart C (difference diary ceiling; D1 = pooled_perq D1 plus r44 D1, deduplicated)')
ids=set(int(r['id']) for r in P if r['grp']=='D1')|set(int(x['id']) for rs in R44.values() for x in rs if x['grp']=='D1')
idsR=set(int(r['id']) for r in P if r['grp']=='right')
def ceil(idset):
    C={}
    for i in idset:
        q=QALL[i]; v=q['video_rel']; cs=caps(v)
        if cs is None: continue
        a,b=sorted([float(q['ev_a']),float(q['ev_b'])]); mid=(a+b)/2
        ev=[j for j in range(len(cs)) if 16*j+16>a-5 and 16*j<b+5]
        if not ev: continue
        evset=set().union(*[cs[j] for j in ev])
        ow=[W(o) for o in q['options']]; g=int(q['gt'])
        if not ow[g]: continue
        cg=cov(ow[g],evset); cw=[cov(ow[k],evset) for k in range(4) if k!=g and ow[k]]
        # nearest other chunk by Jaccard on caption words, > 60 s from evidence
        cand=[j for j in range(len(cs)) if abs(16*j+8-mid)>60 and j not in ev]
        if not cand: continue
        jac=lambda s,t: len(s&t)/max(1,len(s|t))
        nn=max(cand,key=lambda j:jac(cs[j],evset)); nnset=cs[nn]
        diffset=evset-nnset
        C.setdefault(v,[]).append(dict(inev=cg>=0.5, best=(cg>=0.5 and all(cg>c for c in cw)), indiff=cov(ow[g],diffset)>=0.5, innn=cov(ow[g],nnset)>=0.5))
    return C
for nm,idset in (('D1',ids),('right',idsR)):
    C=ceil(idset); n=sum(len(z) for z in C.values())
    for key,lab in (('inev','correct option covered (>=50% content words) by evidence-chunk captions'),('best','... and covered better than every wrong option'),('indiff','... still covered after removing words of the most similar other chunk (difference diary)'),('innn','correct option covered by the most similar other chunk')):
        out.append(f'  {nm} n={n}: {lab}: {F(boot(C,lambda xs,key=key: float(np.mean([x[key] for x in xs]))))}')
open(f'{B}/analysis_ideation16/text16_out.txt','w').write('\n'.join(out)+'\n'); print('\n'.join(out))

