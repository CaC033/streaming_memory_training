
# gate_m5_premise.py — M5 reversed-question contrast, Step 6b CPU gate (run 13)
import json, glob, os, re, collections, math
import numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
rng=np.random.default_rng(13)
def load(pattern, cond=None, reading=None, M=None, score=None):
    D={}
    for f in sorted(f for f in glob.glob(E+'/'+pattern, recursive=True) if os.path.isfile(f)):
        for line in open(f, errors='ignore'):
            try: x=json.loads(line)
            except: continue
            if x.get('kind') not in (None,'q'): continue
            if cond and x.get('cond')!=cond: continue
            if reading and x.get('reading')!=reading: continue
            if M and x.get('M')!=M: continue
            if score and x.get('score_kind')!=score: continue
            if 'logits' not in x: continue
            D[x['id']]=x
    return D
S={}
S['store']=load('ovo_bench/results/lvb_abl/**/*.jsonl','store','main',8192,'use')
S['store_r22']=load('ovo_bench/results/r22/lvb_p*.jsonl','store','main',8192,'use')
S['store_s18']=load('ovo_bench/results/lvb_s18/**/*.jsonl','store','main',8192,'use')
S['other_store']=load('ovo_bench/results/lvb_abl/**/*.jsonl','store','other_store',8192,'use')
S['no_store']=load('ovo_bench/results/lvb_abl/**/*.jsonl','store','no_store',8192,'use')
S['rand']=load('ovo_bench/results/lvb_abl/**/*.jsonl','random','main',8192,'use')
S['full']={**load('ovo_bench/results/lvb_main/**/*.jsonl','full','main'),**load('ovo_bench/results/lvb_topup/**/*.jsonl','full','main')}
print('loaded', {k:len(v) for k,v in S.items()})
EVO={}
for f in glob.glob(E+'/memory_splice/results/lvb_evonly/p*.jsonl'):
    for line in open(f):
        x=json.loads(line); EVO[int(x['uid'])]=x['res']
K1,K2,KQ='evidence only, 1 fps, 320x240','evidence only, 2 fps, 448x336','question only'
er={r['id']:r for r in json.load(open(E+'/ovo_bench/analysis_ideation12/err_rows.json'))}
Q={}
for l in open(E+'/ovo_bench/data/lvb_full_stream.jsonl'):
    q=json.loads(l); Q[q['id']]=q
def bucket(r):
    if r['A']==1: return 'A_right'
    if r['stable']==0: return 'noise'
    if r['F']==1: return 'lost'
    if r.get('EV') is None: return 'unk'
    return 'D1' if r['EV']==1 else 'D2'
BK={i:bucket(r) for i,r in er.items()}
print('buckets', collections.Counter(BK.values()))
# ---------- question tags ----------
PAT={'after':r"\b(after|afterwards|following|subsequent(ly)?|next|then|later|thereafter)\b",
     'before':r"\b(before|prior to|preceding|previous(ly)?|earlier|beforehand)\b",
     'first':r"\b(first|firstly|initially|at the (beginning|start)|in the (beginning|opening)|opening|beginning|starts?|begins?)\b",
     'last':r"\b(last|lastly|final(ly)?|at the end|in the end|ending|end of)\b",
     'ordinal':r"\b(second|third|fourth|fifth) (time|person|one|scene|thing|step)\b"}
ANCH=r"\b(when|while|during|as soon as|at the moment|at the time|meanwhile)\b"
LURE={'after':'before','before':'after','first':'after','last':'before','ordinal':'both'}
def tags(qtext):
    s=qtext.lower(); t=[k for k,p in PAT.items() if re.search(p,s)]
    sides=set(LURE[k] for k in t)
    side=None if not sides else ('both' if len(sides)>1 or 'both' in sides else sides.pop())
    return t, side, bool(re.search(ANCH,s))
COUNT=r"\b(how many|how much|number of|count|times does|times did|how often)\b"
STOP=set("""a an the of to in on at by for with from and or but is are was were be been being this that these those it its
he she they them his her their him who whom whose which what where when why how does did do done has have had not no yes
into onto over under than then there here as so such very just only also can could would should will shall may might
one two some any all each other another same about after before during while video scene shown show shows appear appears
man woman person people someone something thing first last final time""".split())
def stem(w):
    w=re.sub(r'[^a-z0-9]','',w.lower())
    for suf,mn in (('ies',5),('ing',6),('ed',5),('es',5),('s',4)):
        if w.endswith(suf) and len(w)>=mn and not w.endswith('ss'):
            return w[:-len(suf)]+('y' if suf=='ies' else '')
    return w
def words(t): return [stem(w) for w in re.findall(r"[A-Za-z0-9']+",t)]
def content(t): return set(w for w in words(t) if len(w)>=3 and w not in STOP)
# ---------- captions ----------
CAP={}
for f in glob.glob(E+'/memory_splice/results/lvb_cap_hr/*.json'):
    d=json.load(open(f)); v=os.path.basename(f)[:-5]
    CAP[v]=( np.array([(a+b)/2 for a,b in d['chunk_times']]), [set(words(c)) for c in d['captions']] )
NEAR=300.0
def option_feats(q):
    v=q['video_rel']; tc,cw=CAP[v]; a,b=q['ev_a'],q['ev_b']
    qw=content(q['question']); ow=[content(o)-qw for o in q['options']]
    common=set.intersection(*ow) if ow else set(); ow=[w-common for w in ow]
    inr=(tc>=a-16)&(tc<=b+16); bef=tc<a-16; aft=tc>b+16
    befn=bef&(tc>=a-16-NEAR); aftn=aft&(tc<=b+16+NEAR)
    F=[]
    for W in ow:
        if not W: F.append(None); continue
        hit=np.array([len(W&c)/len(W)>=0.5 for c in cw])
        F.append(dict(inn=float(hit[inr].any()), bef=float(hit[bef].any()), aft=float(hit[aft].any()),
                      befn=float(hit[befn].any()), aftn=float(hit[aftn].any()), nw=len(W)))
    return F
rows=[]
for i,q in Q.items():
    t,side,anch=tags(q['question'])
    a,b=q.get('ev_a'),q.get('ev_b')
    whole= a is None or b is None or (b-a)>=0.5*q['duration']
    cnt=bool(re.search(COUNT,q['question'].lower()))
    d=dict(id=i,video=q['video_rel'],bk=BK[i],stable=er[i]['stable'],tags=t,side=side,anch=anch,whole=whole,cnt=cnt,gt=q['gt'],task=q['task'])
    d['dir']= side is not None
    d['elig']= d['dir'] and not whole and not cnt
    for k in ('store','full','other_store','no_store','rand','store_r22','store_s18'):
        if i in S[k]: d['lg_'+k]=S[k][i]['logits']
    if i in EVO:
        for kk,nm in ((K1,'clip1'),(K2,'clip2'),(KQ,'qo')):
            if kk in EVO[i]: d['lg_'+nm]=EVO[i][kk]
    d['F']=None if whole else option_feats(q)
    rows.append(d)
R={d['id']:d for d in rows}
def corr(d,k): return None if 'lg_'+k not in d else int(int(np.argmax(d['lg_'+k]))==d['gt'])
def vboot(units, stat, B=2000):
    # units: list of (video, value-tuple); stat: function(list of values)->float ; resample videos
    vids=sorted(set(u[0] for u in units)); by=collections.defaultdict(list)
    for v,x in units: by[v].append(x)
    est=stat([x for v,x in units]); bs=[]
    for _ in range(B):
        pick=rng.choice(len(vids),len(vids)); xs=[x for j in pick for x in by[vids[j]]]
        bs.append(stat(xs))
    lo,hi=np.nanpercentile(bs,[2.5,97.5]); return est,lo,hi
f1=lambda t:'%+.1f [%+.1f, %+.1f]'%t
f3=lambda t:'%+.3f [%+.3f, %+.3f]'%t
out=[]
def P(*a):
    s=' '.join(str(x) for x in a); print(s); out.append(s)
# ---------- 1. subset recount ----------
P('## 1 subset recount')
for bk in ('D1','D2','A_right','lost','noise','unk'):
    xs=[d for d in rows if d['bk']==bk]
    P(bk,'n',len(xs),'| directional',sum(d['dir'] for d in xs),'| anchor-only(when/while, no direction)',sum((not d['dir']) and d['anch'] for d in xs),
      '| directional & not count & not whole-video',sum(d['elig'] for d in xs),'| videos',len(set(d['video'] for d in xs if d['elig'])))
for bk in ('D1','D2'):
    xs=[d for d in rows if d['bk']==bk and d['elig']]
    P(bk,'eligible by tag', collections.Counter(tuple(d['tags']) for d in xs).most_common(8), '| lure side', collections.Counter(d['side'] for d in xs))
stab=[d for d in rows if d['stable']==1]
P('stable questions',len(stab),'directional',sum(d['dir'] for d in stab))
# ---------- 2. where observable: directional minus other accuracy per condition ----------
P('\n## 2 accuracy gap directional - non-directional (stable questions; video bootstrap; pp)')
for cond in ('store','full','clip1','clip2','qo','other_store','no_store'):
    xs=[d for d in stab if corr(d,cond) is not None]
    units=[(d['video'],(d['dir'],corr(d,cond))) for d in xs]
    def gap(v):
        a=[c for g,c in v if g]; b=[c for g,c in v if not g]
        return 100*(np.mean(a)-np.mean(b)) if a and b else np.nan
    e=vboot(units,gap)
    P(cond,'n',len(xs),'acc dir %.1f other %.1f'%(100*np.mean([corr(d,cond) for d in xs if d['dir']]),100*np.mean([corr(d,cond) for d in xs if not d['dir']])),'gap',f1(e))
# same restricted to the 1114 questions with clip data, so all conditions share items
xs=[d for d in stab if corr(d,'clip2') is not None and corr(d,'full') is not None]
for cond in ('store','full','clip1','clip2'):
    units=[(d['video'],(d['dir'],corr(d,cond))) for d in xs]
    e=vboot(units,lambda v:100*(np.mean([c for g,c in v if g])-np.mean([c for g,c in v if not g])))
    P('same-items',cond,'n',len(xs),'gap',f1(e))
def dd(v):
    a=[f-c for g,f,c in v if g]; b=[f-c for g,f,c in v if not g]; return 100*(np.mean(a)-np.mean(b))
for cl in ('clip1','clip2'):
  for cond in ('full','store'):
    units=[(d['video'],(d['dir'],corr(d,cond),corr(d,cl))) for d in xs]
    P('difference of gaps',cond,'minus',cl,f1(vboot(units,dd)))
# per-question 2x2: clip2 vs full, directional vs not
for g in (True,False):
    ys=[d for d in xs if d['dir']==g]
    t=collections.Counter((corr(d,'clip2'),corr(d,'full')) for d in ys)
    P('2x2 clip2 vs full | directional' if g else '2x2 clip2 vs full | non-directional','n',len(ys),
      'both',t[(1,1)],'only clip',t[(1,0)],'only full',t[(0,1)],'neither',t[(0,0)],'| share of clip-right kept by full %.2f'%(t[(1,1)]/max(1,t[(1,1)]+t[(1,0)])))
# D1/D2 recount with 2 fps clip
for nm in ('clip1','clip2'):
    c=collections.Counter()
    for d in rows:
        if d['bk'] in ('D1','D2') and corr(d,nm) is not None: c[(d['bk'],corr(d,nm),d['elig'])]+=1
    P('recount with',nm,'(bucket, clip right, eligible):',sorted(c.items()))
# ---------- 3. premise: chosen wrong option located on the lure side ----------
P('\n## 3 premise: chosen wrong option vs unchosen wrong options, caption occurrence by region (paired within question, video bootstrap)')
def premise(pop, cond, label):
    U=[]
    for d in pop:
        lg=d.get('lg_'+cond); Fo=d['F']
        if lg is None or Fo is None: continue
        ch=int(np.argmax(lg))
        if ch==d['gt'] or Fo[ch] is None: continue
        un=[j for j in range(len(Fo)) if j not in (ch,d['gt']) and Fo[j] is not None]
        if not un: continue
        side=d['side']
        def lure(f,near=True):
            if side=='both': return max(f['befn'],f['aftn']) if near else max(f['bef'],f['aft'])
            return f[side[:3]+('n' if near else '')]
        def oth(f,near=True):
            if side=='both': return np.nan
            o='aft' if side=='before' else 'bef'; return f[o+('n' if near else '')]
        fc=Fo[ch]; fu=[Fo[j] for j in un]
        U.append((d['video'],dict(
            lure_c=lure(fc), lure_u=np.mean([lure(f) for f in fu]),
            lureA_c=lure(fc,False), lureA_u=np.mean([lure(f,False) for f in fu]),
            oth_c=oth(fc), oth_u=np.mean([oth(f) for f in fu]),
            in_c=fc['inn'], in_u=np.mean([f['inn'] for f in fu]),
            gt_in=np.nan if Fo[d['gt']] is None else Fo[d['gt']]['inn'],
            any_c=max(fc['bef'],fc['aft'],fc['inn']), any_u=np.mean([max(f['bef'],f['aft'],f['inn']) for f in fu]))))
    if not U: P(label,'n=0'); return
    m=lambda k:(lambda v:np.nanmean([x[k] for x in v]))
    diff=lambda a,b:(lambda v:100*(np.nanmean([x[a] for x in v])-np.nanmean([x[b] for x in v])))
    did=lambda v:100*np.nanmean([(x['lure_c']-x['oth_c'])-(x['lure_u']-x['oth_u']) for x in v])
    P('%s | n=%d questions, %d videos'%(label,len(U),len(set(u[0] for u in U))))
    P('   lure side within 5 min: chosen %.3f unchosen %.3f diff(pp) %s'%(m('lure_c')([u[1] for u in U]),m('lure_u')([u[1] for u in U]),f1(vboot(U,diff('lure_c','lure_u')))))
    P('   lure side anywhere:     chosen %.3f unchosen %.3f diff(pp) %s'%(m('lureA_c')([u[1] for u in U]),m('lureA_u')([u[1] for u in U]),f1(vboot(U,diff('lureA_c','lureA_u')))))
    P('   other side within 5 min: chosen %.3f unchosen %.3f ; direction-specific DiD (lure-other, chosen-unchosen) pp %s'%(m('oth_c')([u[1] for u in U]),m('oth_u')([u[1] for u in U]),f1(vboot(U,did))))
    P('   inside evidence span:   chosen %.3f unchosen %.3f diff(pp) %s ; gt inside span %.3f'%(m('in_c')([u[1] for u in U]),m('in_u')([u[1] for u in U]),f1(vboot(U,diff('in_c','in_u'))),m('gt_in')([u[1] for u in U])))
    P('   anywhere in video:      chosen %.3f unchosen %.3f diff(pp) %s'%(m('any_c')([u[1] for u in U]),m('any_u')([u[1] for u in U]),f1(vboot(U,diff('any_c','any_u')))))
    return U
for cond in ('full','store'):
    for nm,pop in (('D1 eligible',[d for d in rows if d['bk']=='D1' and d['elig']]),
                   ('D2 eligible',[d for d in rows if d['bk']=='D2' and d['elig']]),
                   ('D1+D2 eligible',[d for d in rows if d['bk'] in('D1','D2') and d['elig']]),
                   ('all eligible directional (any bucket) wrong under this cond',[d for d in rows if d['elig']]),
                   ('CONTROL non-directional, not count/whole, wrong (lure side := before)',[dict(d,side='before') for d in rows if not d['dir'] and not d['whole'] and not d['cnt']])):
        premise(pop,cond,'['+cond+'] '+nm)
# ---------- 4. derivation check: direction sensitivity of option logits ----------
P('\n## 4 within-question regression of centred option logits on caption-occurrence features (directional eligible, side != both)')
def regress(pop, cond, B=1000):
    X=[];Y=[];V=[]
    for d in pop:
        lg=d.get('lg_'+cond); Fo=d['F']
        if lg is None or Fo is None or d['side']=='both' or any(f is None for f in Fo): continue
        s=d['side']; o='aft' if s=='before' else 'bef'
        x=np.array([[f['inn'],f[s[:3]+'n'],f[o+'n'],f['nw']] for f in Fo]); y=np.array(lg,float)
        X.append(x-x.mean(0)); Y.append(y-y.mean()); V.append(d['video'])
    if len(X)<20: P(cond,'too few',len(X)); return None
    def fit(idx):
        xx=np.concatenate([X[i] for i in idx]); yy=np.concatenate([Y[i] for i in idx])
        return np.linalg.lstsq(xx,yy,rcond=None)[0]
    allidx=list(range(len(X))); b0=fit(allidx)
    vids=sorted(set(V)); byv=collections.defaultdict(list)
    for i,v in enumerate(V): byv[v].append(i)
    bs=[]
    for _ in range(B):
        pick=rng.choice(len(vids),len(vids)); bs.append(fit([i for j in pick for i in byv[vids[j]]]))
    bs=np.array(bs); lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
    kap=bs[:,2]-bs[:,1]; kl,kh=np.percentile(kap,[2.5,97.5])
    P(cond,'n_q',len(X),'| beta in-span %.3f [%.3f,%.3f] | lure side %.3f [%.3f,%.3f] | other side %.3f [%.3f,%.3f] | kappa = other - lure %.3f [%.3f,%.3f]'%(
        b0[0],lo[0],hi[0],b0[1],lo[1],hi[1],b0[2],lo[2],hi[2],b0[2]-b0[1],kl,kh))
    return b0[2]-b0[1], (kl,kh)
KAP={}
for cond in ('full','store','clip2','qo','other_store'):
    r=regress([d for d in rows if d['elig']],cond)
    if r: KAP[cond]=r
P('control: non-directional questions with side:=before (kappa should be ~0)')
for cond in ('full','store'):
    regress([dict(d,side='before') for d in rows if not d['dir'] and not d['whole'] and not d['cnt']],cond)
# ---------- 5. brute-force simulation of the contrast on D1/D2 ----------
P('\n## 5 simulated reversed-question contrast s = 2 l(q) - l(q\'), l(o|q\') = l(o|q) - 2*kappa*g(o) + noise; g=+1 in span only, -1 lure side only')
# run-to-run logit noise from the three store-A runs
dv=[]
for d in rows:
    if 'lg_store' in d and 'lg_store_r22' in d:
        a=np.array(d['lg_store'])-np.mean(d['lg_store']); b=np.array(d['lg_store_r22'])-np.mean(d['lg_store_r22']); dv.extend(list(a-b))
sig=np.std(dv)/math.sqrt(2) if dv else 0.3
P('run-to-run option-logit noise sigma (store main vs r22, centred) %.3f from %d option pairs'%(sig,len(dv)))
def simulate(pop,cond,kappa,sigma,reps=200):
    gains=[]
    for _ in range(reps):
        res=0;brk=0
        for d in pop:
            lg=d.get('lg_'+cond); Fo=d['F']
            if lg is None: continue
            lg=np.array(lg,float); base=int(np.argmax(lg))==d['gt']
            if not d['elig'] or Fo is None or d['side']=='both':
                continue   # rewriter copies the question: s = l(q), no change
            s=d['side']
            g=np.array([0 if f is None else (f['inn']>0 and f[s[:3]]==0) - (f[s[:3]]>0 and f['inn']==0) for f in Fo],float)
            lq2=lg-2*kappa*g+rng.normal(0,sigma,len(lg))
            sc=2*lg-lq2; new=int(np.argmax(sc))==d['gt']
            res+=(new and not base); brk+=(base and not new)
        gains.append((res,brk))
    g=np.array(gains); return g[:,0].mean(),g[:,1].mean(),(g[:,0]-g[:,1]).mean()
for cond in ('store','full'):
    kap=KAP.get(cond,(0,(0,0)))
    for kname,kv in (('kappa_hat',kap[0]),('kappa_CI_hi',kap[1][1]),('kappa=0.5',0.5),('kappa=1.0',1.0)):
        for sg in (0.0,sig):
            for nm,pop in (('D1',[d for d in rows if d['bk']=='D1']),('D2',[d for d in rows if d['bk']=='D2']),('all1549',rows)):
                r_,b_,n_=simulate(pop,cond,kv,sg,reps=50 if sg>0 else 1)
                P('[%s] %s=%.3f sigma=%.2f %s: rescued %.1f broken %.1f net %+.1f'%(cond,kname,kv,sg,nm,r_,b_,n_))
# closed-form check (sigma=0): rescue iff gt wrong, and 2kappa*(g_gt-g_w) margin flips -> count directly
P('closed form (sigma=0): s = l(q) + 2*kappa*g, so content term c is NOT cancelled; only the direction term is re-weighted (x3 vs c at lambda=1)')
# ---------- 6. proxy -> target ----------
P('\n## 6 proxy->target: accuracy when some wrong option occurs on the lure side within 5 min (eligible directional, video bootstrap)')
for cond in ('full','store','clip2'):
    units=[]
    for d in rows:
        if not d['elig'] or d['F'] is None or corr(d,cond) is None: continue
        s=d['side']
        def lu(f): return (max(f['befn'],f['aftn']) if s=='both' else f[s[:3]+'n'])
        has=any(f is not None and lu(f)>0 for j,f in enumerate(d['F']) if j!=d['gt'])
        units.append((d['video'],(has,corr(d,cond))))
    e=vboot(units,lambda v:100*(np.mean([c for h,c in v if h])-np.mean([c for h,c in v if not h])))
    P(cond,'n',len(units),'with lure %d acc %.1f | without %d acc %.1f | diff'%(sum(h for _,(h,c) in units),100*np.mean([c for _,(h,c) in units if h]),sum(not h for _,(h,c) in units),100*np.mean([c for _,(h,c) in units if not h])),f1(e))
# ---------- 7. power ----------
P('\n## 7 power: paired differences between existing conditions on the target subsets (number of questions; video bootstrap)')
for nm,pop in (('D1 eligible',[d for d in rows if d['bk']=='D1' and d['elig']]),('D2 eligible',[d for d in rows if d['bk']=='D2' and d['elig']]),
               ('D2 all',[d for d in rows if d['bk']=='D2']),('D1 all',[d for d in rows if d['bk']=='D1']),('D1+D2 eligible',[d for d in rows if d['bk'] in ('D1','D2') and d['elig']])):
    for a,b in (('store_r22','store'),('store_s18','store'),('rand','store'),('other_store','store'),('no_store','store')):
        units=[(d['video'],(corr(d,a),corr(d,b))) for d in pop if corr(d,a) is not None and corr(d,b) is not None]
        if len(units)<10: continue
        e=vboot(units,lambda v:float(sum(x-y for x,y in v)))
        hw=(e[2]-e[1])/2
        P('%s n=%d | %s - %s: %+.0f [%+.0f, %+.0f] questions, half-width %.1f -> MDE(80%%) ~ %.1f'%(nm,len(units),a,b,e[0],e[1],e[2],hw,hw*2.8/1.96))
# kvcodec store dumps
kv=[os.path.basename(f)[:-3] for f in glob.glob(E+'/ovo_bench/results/lvb_kvcodec/*.pt') if not f.endswith('_cov.pt')]
P('\nkvcodec store-dump videos',kv,'| eligible D1/D2 questions in them',sum(1 for d in rows if d['video'] in kv and d['elig'] and d['bk'] in ('D1','D2')),
  '| eligible directional any bucket',sum(1 for d in rows if d['video'] in kv and d['elig']))
json.dump([{k:v for k,v in d.items() if not k.startswith('lg_')} for d in rows if d['elig']],open('gate_m5_rows.json','w'))
open('gate_m5_premise.out','w').write('\n'.join(out))


# ---------- 8. ceiling: story-consistent questions ----------
P('\n## 8 ceiling: D1/D2 eligible questions where the M5 story applies (chosen wrong option occurs on lure side within 5 min and not in span; gt occurs in span)')
for cond in ('store','full'):
    for bk in ('D1','D2'):
        n=0; story=0; lure_only=0; other_only=0; gtin=0
        for d in rows:
            if d['bk']!=bk or not d['elig'] or d['F'] is None or 'lg_'+cond not in d: continue
            ch=int(np.argmax(d['lg_'+cond])); fc=d['F'][ch]; fg=d['F'][d['gt']]
            if ch==d['gt'] or fc is None: continue
            n+=1; s=d['side']
            lu = max(fc['befn'],fc['aftn']) if s=='both' else fc[s[:3]+'n']
            ot = 0 if s=='both' else fc[('aft' if s=='before' else 'bef')+'n']
            g_in = fg is not None and fg['inn']>0
            gtin+=g_in
            if lu and not fc['inn'] and g_in: story+=1
            if s!='both':
                lure_only+= (lu>0 and ot==0); other_only+=(ot>0 and lu==0)
        P('[%s] %s n=%d | story-consistent %d | gt found in span %d | chosen on lure side only %d vs other side only %d (sign test p=%.2f)'%(
            cond,bk,n,story,gtin,lure_only,other_only, min(1,2*sum(math.comb(lure_only+other_only,k) for k in range(0,min(lure_only,other_only)+1))/2**max(1,lure_only+other_only))))
open('gate_m5_premise.out','w').write('\n'.join(out))


# ---------- 9. answers to the opposing review ----------
P('\n## 9 checks requested by the opposing review')
def units_for(pop,cond,grp):
    U=[]
    for d in pop:
        lg=d.get('lg_'+cond); Fo=d['F']
        if lg is None or Fo is None: continue
        ch=int(np.argmax(lg))
        if ch==d['gt'] or Fo[ch] is None: continue
        un=[j for j in range(len(Fo)) if j not in (ch,d['gt']) and Fo[j] is not None]
        if not un or d['side']=='both': continue
        s=d['side']; o='aft' if s=='before' else 'bef'
        fc=Fo[ch]; fu=[Fo[j] for j in un]
        lur=fc[s[:3]+'n']-np.mean([f[s[:3]+'n'] for f in fu]); oth=fc[o+'n']-np.mean([f[o+'n'] for f in fu])
        anyd=max(fc['bef'],fc['aft'],fc['inn'])-np.mean([max(f['bef'],f['aft'],f['inn']) for f in fu])
        U.append((d['video'],(grp,lur,lur-oth,anyd)))
    return U
for cond in ('store','full'):
    Ud=units_for([d for d in rows if d['bk'] in ('D1','D2') and d['elig']],cond,1)
    Uc=units_for([dict(d,side='before') for d in rows if not d['dir'] and not d['whole'] and not d['cnt'] and d['bk'] in ('D1','D2')],cond,0)
    Ucall=units_for([dict(d,side='before') for d in rows if not d['dir'] and not d['whole'] and not d['cnt']],cond,0)
    for nm,Uc_ in (('control = non-directional D1/D2',Uc),('control = all non-directional wrong',Ucall)):
        UU=Ud+Uc_
        for k,lab in ((1,'lure-side enrichment'),(2,'direction-specific DiD (lure-other)'),(3,'anywhere enrichment')):
            st=lambda v,k=k:100*(np.mean([x[k] for x in v if x[0]==1])-np.mean([x[k] for x in v if x[0]==0]))
            P('[%s] directional D1+D2 (n=%d) minus %s (n=%d): %s pp %s'%(cond,len(Ud),nm,len(Uc_),lab,f1(vboot(UU,st))))
# pooled sign test lure-only vs other-only, D1+D2
for cond in ('store','full'):
    lo=ot=0
    for d in rows:
        if d['bk'] not in ('D1','D2') or not d['elig'] or d['F'] is None or d['side']=='both': continue
        ch=int(np.argmax(d['lg_'+cond])); fc=d['F'][ch]
        if ch==d['gt'] or fc is None: continue
        s=d['side']; a=fc[s[:3]+'n']; b=fc[('aft' if s=='before' else 'bef')+'n']
        lo+=(a>0 and b==0); ot+=(b>0 and a==0)
    n=lo+ot; p=min(1,2*sum(math.comb(n,k) for k in range(0,min(lo,ot)+1))/2**n)
    P('[%s] pooled D1+D2 sign test: chosen wrong option on lure side only %d vs other side only %d, two-sided p=%.3f'%(cond,lo,ot,p))
# kappa vs accuracy gap: is the directional accuracy gap also present when memory is absent or foreign?
P('directional accuracy gap by condition is in section 2: store -7.1, full -7.1, other_store -3.8, no_store -1.1, clip2 -3.3, qo +2.1 (pp)')
open('gate_m5_premise.out','w').write('\n'.join(out))

