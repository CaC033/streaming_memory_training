# gate_whatwhen.py — run-13 Step 6b gate for card WhatWhen ("bounded store A keeps WHAT but loses WHEN")
# FROZEN RULES (written before any output of this script was seen):
#  R1 option words: content words of the option minus question words minus words common to all options (as gate_m5_premise.py)
#  R2 caption hit: >=50% of option words in a 16-s high-res caption; only caption chunks with midpoint <= question realtime
#  R3 regions: in-span = [ev_a-16, ev_b+16]; out = any other visible chunk; any = in or out; outonly = out and not in
#  R4 lure index (per condition, questions it gets wrong): L = f(chosen wrong) - mean f(unchosen wrong), f in {any, outonly, in}
#  R5 'no temporal reference' (strict): no clock time in question, no clock options, no M5 direction tag, no when/while anchor
#  R6 clock question: regex \b\d{1,2}:\d{2}(:\d{2})?\b in the question; clock-option question: >=2 options contain that regex
#  R7 age = realtime - ev_b; bins [0,8] (inside the 984-token recent window, ~8 chunks), (8,120], (120,600], (600,1800], >1800 s
#  R8 all CIs: video-cluster bootstrap, 2000 resamples, seed 13; paired within question where stated
import json, glob, os, re, collections, math, sys
import numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'; OB=E+'/ovo_bench'
rng=np.random.default_rng(13); NB=2000
def files(pats):
    out=[]
    for p in pats: out+= [f for f in glob.glob(OB+'/'+p, recursive=True) if os.path.isfile(f)]
    return sorted(out)
def load(pats, cond, reading='main', M=8192, score='use', pref=None):
    D={}
    for f in files(pats):
        if pref and not os.path.basename(f).startswith(pref): continue
        for line in open(f, errors='ignore'):
            try: x=json.loads(line)
            except: continue
            if x.get('kind') not in (None,'q') or 'logits' not in x: continue
            if x.get('cond')!=cond or x.get('reading')!=reading: continue
            if M and x.get('M')!=M: continue
            if score and x.get('score_kind')!=score: continue
            D[x['id']]=x
    return D
MT=['results/lvb_main/*.jsonl','results/lvb_topup/*.jsonl']
S={}
S['sN']=load(['results/lvb_abl/*.jsonl'],'store')                       # store A, no grouping (ovo-03 ablation; M5 gate's 'store')
S['oN']=load(['results/lvb_abl/*.jsonl'],'store','other_store')
S['nN']=load(['results/lvb_abl/*.jsonl'],'store','no_store')
S['rand']=load(['results/lvb_abl/*.jsonl'],'random')
S['sG']=load(MT,'store',pref='store_use_b0')                             # store A, grouped (ovo_stream6 main)
S['oG']=load(MT,'store','other_store',pref='store_use_b0')
S['nG']=load(MT,'store','no_store',pref='store_use_b0')
S['r22']=load(['results/r22/lvb_p*.jsonl'],'store')
S['full']=load(MT,'full',pref='full_use_b0')
S['deltas']=load(MT,'deltas',pref='deltas_use_b4')                       # DeltaS: whole chunks kept WITH their timestamp tokens
S['window']=load(MT,'window',pref='window_use_b0')                      # recent ~8K tokens only, timestamps kept
print('loaded',{k:len(v) for k,v in S.items()})
EVO={}
for f in glob.glob(E+'/memory_splice/results/lvb_evonly/p*.jsonl'):
    for line in open(f):
        x=json.loads(line); EVO[int(x['uid'])]=x['res']
K1,K2,KQ='evidence only, 1 fps, 320x240','evidence only, 2 fps, 448x336','question only'
er={r['id']:r for r in json.load(open(OB+'/analysis_ideation12/err_rows.json'))}
Q={}
for l in open(OB+'/data/lvb_full_stream.jsonl'):
    q=json.loads(l); Q[q['id']]=q
def bucket(r):
    if r['A']==1: return 'A_right'
    if r['stable']==0: return 'noise'
    if r['F']==1:
        if r['nb'] is None: return 'lost?'
        return 'lost1a' if r['nb']==0 else ('lost1b' if r['B']==1 else 'lost1c')
    if r.get('EV') is None: return 'unk'
    return 'D1' if r['EV']==1 else 'D2'
BK={i:bucket(r) for i,r in er.items()}
print('buckets',sorted(collections.Counter(BK.values()).items()))
PAT={'after':r"\b(after|afterwards|following|subsequent(ly)?|next|then|later|thereafter)\b",
     'before':r"\b(before|prior to|preceding|previous(ly)?|earlier|beforehand)\b",
     'first':r"\b(first|firstly|initially|at the (beginning|start)|in the (beginning|opening)|opening|beginning|starts?|begins?)\b",
     'last':r"\b(last|lastly|final(ly)?|at the end|in the end|ending|end of)\b",
     'ordinal':r"\b(second|third|fourth|fifth) (time|person|one|scene|thing|step)\b"}
ANCH=r"\b(when|while|during|as soon as|at the moment|at the time|meanwhile)\b"
CLK=r"\b\d{1,2}:\d{2}(:\d{2})?\b"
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
CAP={}
for f in glob.glob(E+'/memory_splice/results/lvb_cap_hr/*.json'):
    d=json.load(open(f)); v=os.path.basename(f)[:-5]
    CAP[v]=(np.array([(a+b)/2 for a,b in d['chunk_times']]), [set(words(c)) for c in d['captions']])
def feats(q, restrict=True):
    v=q['video_rel']
    if v not in CAP or q.get('ev_a') is None: return None
    tc,cw=CAP[v]; a,b=q['ev_a'],q['ev_b']
    vis=(tc<=q['realtime']+1e-6) if restrict else np.ones(len(tc),bool)
    qw=content(q['question']); ow=[content(o)-qw for o in q['options']]
    common=set.intersection(*ow) if ow else set(); ow=[w-common for w in ow]
    inr=(tc>=a-16)&(tc<=b+16)&vis; outr=(~((tc>=a-16)&(tc<=b+16)))&vis
    F=[]
    for W in ow:
        if not W: F.append(None); continue
        hit=np.array([len(W&c)/len(W)>=0.5 for c in cw])
        i_=float(hit[inr].any()); o_=float(hit[outr].any())
        F.append(dict(inn=i_, out=o_, any=max(i_,o_), outonly=float(o_ and not i_)))
    return F
rows=[]
for i,q in Q.items():
    s=q['question'].lower(); t=[k for k,p in PAT.items() if re.search(p,s)]
    a,b=q.get('ev_a'),q.get('ev_b')
    whole= a is None or b is None or (b-a)>=0.5*q['duration']
    qclk=bool(re.search(CLK,q['question'])); oclk=sum(bool(re.search(CLK,o)) for o in q['options'])>=2
    d=dict(id=i,video=q['video_rel'],bk=BK[i],stable=er[i]['stable'],nb=er[i]['nb'],gt=q['gt'],task=q['task'],
           qclk=qclk,oclk=oclk,dirtag=bool(t),anch=bool(re.search(ANCH,s)),whole=whole,dur=q['duration'],
           age=None if b is None else q['realtime']-b, span=None if a is None else b-a)
    d['clock']=qclk or oclk
    d['notemp']=(not qclk) and (not oclk) and (not t) and (not d['anch'])
    for k in S:
        if i in S[k]: d['lg_'+k]=S[k][i]['logits']
    if i in EVO:
        for kk,nm in ((K1,'clip1'),(K2,'clip2'),(KQ,'qo')):
            if kk in EVO[i]: d['lg_'+nm]=EVO[i][kk]
    d['F']=None if whole else feats(q); d['Fu']=None if whole else feats(q,False)
    rows.append(d)
def pred(d,k): return None if 'lg_'+k not in d else int(np.argmax(d['lg_'+k]))
def corr(d,k): p=pred(d,k); return None if p is None else int(p==d['gt'])
def margin(d,k):
    if 'lg_'+k not in d: return None
    lg=np.array(d['lg_'+k],float); o=np.delete(lg,d['gt']); return float(lg[d['gt']]-o.max())
def vboot(units, stat, B=NB):
    vids=sorted(set(u[0] for u in units)); by=collections.defaultdict(list)
    for v,x in units: by[v].append(x)
    est=stat([x for v,x in units]); bs=[]
    for _ in range(B):
        pick=rng.choice(len(vids),len(vids)); xs=[x for j in pick for x in by[vids[j]]]
        bs.append(stat(xs))
    lo,hi=np.nanpercentile(bs,[2.5,97.5]); return est,lo,hi
f1=lambda t:'%+.1f [%+.1f, %+.1f]'%t
def P(*a): print(' '.join(str(x) for x in a)); sys.stdout.flush()
mean=lambda v:float(np.nanmean(v)) if len(v) else np.nan
CONDS=['full','sN','sG','r22','nN','oN','nG','oG','rand','deltas','window','clip1','clip2','qo']
# ---------- 0 code-level facts ----------
P('## 0 code-level facts from saved records')
vt=collections.defaultdict(list)
for f in files(MT+['results/lvb_abl/*.jsonl']):
    for line in open(f, errors='ignore'):
        try: x=json.loads(line)
        except: continue
        if x.get('kind')=='video': vt[(x['cond'],os.path.basename(f).rsplit('_p',1)[0])].append(x)
for k,xs in sorted(vt.items()):
    ch=sum(x['chunks'] for x in xs); sec=sum(x['sec_stream'] for x in xs)
    P(k,'videos',len(xs),'chunk_tok %.2f vis_tok %.2f non-visual/chunk %.2f'%(mean([x['chunk_tok_mean'] for x in xs]),mean([x['vis_tok_mean'] for x in xs]),mean([x['chunk_tok_mean']-x['vis_tok_mean'] for x in xs])),
      '| stream s/chunk %.4f | total stream GPU-h %.2f'%(sec/ch, sec/3600))
r22ts=collections.Counter()
for f in files(['results/r22/lvb_p*.jsonl']):
    for line in open(f):
        x=json.loads(line)
        if x.get('reading')=='main': r22ts[(x.get('keep_ts'),x.get('n_ts_store'))]+=1
P('r22 main rows (keep_ts, n_ts_store):',dict(r22ts))
nrec=[S['sN'][i]['n_recent'] for i in S['sN']]; nst=[S['sN'][i]['n_store'] for i in S['sN']]
P('sN n_recent median %d (%.1f chunks of 122.9 tokens) | n_store median %d'%(np.median(nrec),np.median(nrec)/122.9,np.median(nst)))
P('accuracy (all 1549 where present):',{k:'%.1f/%d'%(100*mean([corr(d,k) for d in rows if corr(d,k) is not None]),sum(corr(d,k) is not None for d in rows)) for k in CONDS})
P('question counts: clock(q) %d clock-options %d clock(any) %d | notemp strict %d | whole-video %d | ages: '%(sum(d['qclk'] for d in rows),sum(d['oclk'] for d in rows),sum(d['clock'] for d in rows),sum(d['notemp'] for d in rows),sum(d['whole'] for d in rows)),
  collections.Counter(('<=8s' if d['age']<=8 else '8-120' if d['age']<=120 else '120-600' if d['age']<=600 else '600-1800' if d['age']<=1800 else '>1800') for d in rows if d['age'] is not None))
AGEB=[(0,8,'<=8s'),(8,120,'8s-2m'),(120,600,'2-10m'),(600,1800,'10-30m'),(1800,1e9,'>30m')]
def agebin(d):
    if d['age'] is None: return None
    for lo,hi,nm in AGEB:
        if (d['age']<=hi and d['age']>lo) or (lo==0 and d['age']<=hi): return nm
# ---------- 1 lure index per condition on its own wrong set ----------
P('\n## 1 lure index L = f(chosen wrong) - mean f(unchosen wrong), own wrong set, pp, video bootstrap')
def lure_units(pop, k, key='any', FF='F'):
    U=[]
    for d in pop:
        p=pred(d,k); Fo=d[FF]
        if p is None or Fo is None or p==d['gt'] or Fo[p] is None: continue
        un=[j for j in range(len(Fo)) if j not in (p,d['gt']) and Fo[j] is not None]
        if not un: continue
        U.append((d['video'], 100*(Fo[p][key]-np.mean([Fo[j][key] for j in un]))))
    return U
for nm,pop in (('all',rows),('notemp strict',[d for d in rows if d['notemp']]),('temporal ref (clock/dir/anchor)',[d for d in rows if not d['notemp']])):
    for key in ('any','outonly','inn'):
        line=[]
        for k in ('full','sN','sG','nN','oN','rand','deltas','window','clip2','qo'):
            U=lure_units(pop,k,key)
            if len(U)<15: line.append('%s n<15'%k); continue
            line.append('%s n=%d %s'%(k,len(U),f1(vboot(U,mean))))
        P('[%s] f=%s | '%(nm,key)+' | '.join(line))
U=lure_units([d for d in rows if d['notemp']],'sN','any','Fu'); P('[notemp, captions NOT restricted to realtime (as M5)] sN any n=%d %s'%(len(U),f1(vboot(U,mean))))
# ---------- 2 paired: same question wrong under both conditions ----------
P('\n## 2 paired lure difference on questions wrong under BOTH conditions (pp; L_a - L_b)')
def Lq(d,k,key):
    p=pred(d,k); Fo=d['F']
    if p is None or Fo is None or p==d['gt'] or Fo[p] is None: return None
    un=[j for j in range(len(Fo)) if j not in (p,d['gt']) and Fo[j] is not None]
    if not un: return None
    return 100*(Fo[p][key]-np.mean([Fo[j][key] for j in un]))
for nm,pop in (('all',rows),('notemp strict',[d for d in rows if d['notemp']])):
    for a,b in (('sN','full'),('sG','full'),('sN','nN'),('sN','oN'),('sN','rand'),('sN','deltas'),('full','nN'),('deltas','full'),('sN','clip2')):
        for key in ('any','outonly'):
            U=[]
            for d in pop:
                x,y=Lq(d,a,key),Lq(d,b,key)
                if x is None or y is None: continue
                U.append((d['video'],x-y))
            if len(U)<15: P('[%s] %s-%s %s n<15'%(nm,a,b,key)); continue
            P('[%s] %s - %s f=%s n=%d same option chosen %.2f diff %s'%(nm,a,b,key,len(U),np.mean([u[1]==0 for u in U]),f1(vboot(U,mean))))
# ---------- 3 selection-free share check ----------
P('\n## 3 where the extra errors go: share of (cond - full) extra errors that land on in-video wrong options vs availability')
def share_units(pop,k,key='any'):
    U=[]
    for d in pop:
        Fo=d['F']; pa,pb=pred(d,k),pred(d,'full')
        if Fo is None or pa is None or pb is None or any(f is None for f in Fo): continue
        wr=[j for j in range(len(Fo)) if j!=d['gt']]
        av=np.mean([Fo[j][key] for j in wr])
        ia=int(pa!=d['gt'] and Fo[pa][key]==1); oa=int(pa!=d['gt'] and Fo[pa][key]==0)
        ib=int(pb!=d['gt'] and Fo[pb][key]==1); ob=int(pb!=d['gt'] and Fo[pb][key]==0)
        U.append((d['video'],(ia-ib,oa-ob,av,ia,oa,ib,ob)))
    return U
def shr(v):
    di=sum(x[0] for x in v); do=sum(x[1] for x in v); av=np.mean([x[2] for x in v])
    return 100*(di/(di+do)-av) if (di+do)>0 else np.nan
def ownshare(v, which):
    i=sum(x[3 if which=='a' else 5] for x in v); o=sum(x[4 if which=='a' else 6] for x in v); av=np.mean([x[2] for x in v])
    return 100*(i/(i+o)-av) if i+o else np.nan
for nm,pop in (('all',rows),('notemp strict',[d for d in rows if d['notemp']])):
    for k in ('sN','sG','nN','oN','rand','deltas','window'):
        for key in ('any','outonly'):
            U=share_units(pop,k,key)
            if len(U)<30: continue
            di=sum(u[1][0] for u in U); do=sum(u[1][1] for u in U); av=np.mean([u[1][2] for u in U])
            P('[%s] %s f=%s n=%d | extra errors on in-video %+d, on not-in-video %+d | availability %.3f | extra-error share minus availability %s | own-error share minus availability: %s %s, full %s'%(
                nm,k,key,len(U),di,do,av,f1(vboot(U,shr)),k,f1(vboot(U,lambda v:ownshare(v,'a'))),f1(vboot(U,lambda v:ownshare(v,'b')))))
# ---------- 4 age dose-response ----------
P('\n## 4 age dose-response (age = realtime - ev_b)')
for lo,hi,nm in AGEB:
    pop=[d for d in rows if agebin(d)==nm]
    acc={k:mean([corr(d,k) for d in pop if corr(d,k) is not None]) for k in ('full','sN','sG','deltas','window','nN')}
    U=[(d['video'],(corr(d,'full'),corr(d,'sN'))) for d in pop if corr(d,'full') is not None and corr(d,'sN') is not None]
    g=vboot(U,lambda v:100*(np.mean([a for a,b in v])-np.mean([b for a,b in v])))
    L1=lure_units(pop,'sN'); L2=lure_units(pop,'full')
    UU=[]
    for d in pop:
        x,y=Lq(d,'sN','any'),Lq(d,'full','any')
        if x is not None and y is not None: UU.append((d['video'],x-y))
    SH=share_units(pop,'sN')
    P('%-7s n=%4d videos=%3d | acc full %.1f sN %.1f sG %.1f deltas %.1f window %.1f no_store %.1f | gap full-sN %s'%(nm,len(pop),len(set(d['video'] for d in pop)),*[100*acc[k] for k in ('full','sN','sG','deltas','window','nN')],f1(g)))
    P('        lure any sN n=%d %s | full n=%d %s | paired sN-full n=%d %s | extra-error share-availability %s'%(
        len(L1),f1(vboot(L1,mean)) if len(L1)>=8 else 'n<8',len(L2),f1(vboot(L2,mean)) if len(L2)>=8 else 'n<8',len(UU),f1(vboot(UU,mean)) if len(UU)>=8 else 'n<8',f1(vboot(SH,shr)) if len(SH)>=30 else 'n<30'))
# trend: old (>10 min) minus mid (8 s-10 min), notemp and all
for nm,pop in (('all',rows),('notemp strict',[d for d in rows if d['notemp']])):
    U=[]
    for d in pop:
        ab=agebin(d)
        if ab in (None,'<=8s'): continue
        x=Lq(d,'sN','any')
        if x is not None: U.append((d['video'],(ab in ('10-30m','>30m'),x)))
    st=lambda v:np.mean([x for g,x in v if g])-np.mean([x for g,x in v if not g])
    P('[%s] sN lure (any), old (>10 min) minus mid (8 s-10 min): n=%d %s'%(nm,len(U),f1(vboot(U,st))))
    U=[(d['video'],(agebin(d)=='<=8s',Lq(d,'sN','any'))) for d in pop if agebin(d) is not None and Lq(d,'sN','any') is not None]
    P('[%s] sN lure (any), recent window (<=8 s) minus older: n_recent=%d %s'%(nm,sum(g for v,(g,x) in U),f1(vboot(U,st))))
# ---------- 5 clock questions ----------
P('\n## 5 clock questions: (full - cond) gap on clock minus gap on non-clock (diff-in-gap), pp, video bootstrap')
def dig(pop,k,flag):
    U=[(d['video'],(d[flag],corr(d,'full'),corr(d,k))) for d in pop if corr(d,'full') is not None and corr(d,k) is not None]
    def st(v):
        a=[f-c for g,f,c in v if g]; b=[f-c for g,f,c in v if not g]
        return 100*(np.mean(a)-np.mean(b)) if a and b else np.nan
    n1=sum(u[1][0] for u in U)
    return len(U),n1,mean([u[1][2] for u in U if u[1][0]]),mean([u[1][1] for u in U if u[1][0]]),vboot(U,st)
for flag in ('qclk','oclk','clock'):
    for k in ('sN','sG','r22','nN','oN','rand','deltas','window','clip1','clip2'):
        n,n1,ac,af,e=dig(rows,k,flag)
        P('[%s] %-6s n=%d clock n=%d acc cond %.1f full %.1f | diff-in-gap %s'%(flag,k,n,n1,100*ac,100*af,f1(e)))
P('clock(q) by age:')
for lo,hi,nm in AGEB:
    pop=[d for d in rows if agebin(d)==nm and d['qclk']]
    P('  %-7s n=%d full %.1f sN %.1f sG %.1f deltas %.1f window %.1f'%(nm,len(pop),*[100*mean([corr(d,k) for d in pop if corr(d,k) is not None]) for k in ('full','sN','sG','deltas','window')]))
P('clock(any) by bucket:',sorted(collections.Counter(d['bk'] for d in rows if d['clock']).items()))
# ---------- 6 simplified model: content-only choice among in-video options ----------
P('\n## 6 simplified model: if a question loses its time binding (prob phi) the store picks among options present in the video;')
P('   acc(k) = a0 - phi*P(full right)*k/(1+k) with k = number of wrong options present in the video; check gap(k) on all questions')
for nm,pop in (('all',rows),('notemp strict',[d for d in rows if d['notemp']]),('clock(any)',[d for d in rows if d['clock']])):
    U=[]
    for d in pop:
        Fo=d['F']
        if Fo is None or any(f is None for f in Fo) or corr(d,'full') is None or corr(d,'sN') is None: continue
        if Fo[d['gt']]['any']!=1: continue
        k=int(sum(Fo[j]['any'] for j in range(len(Fo)) if j!=d['gt']))
        U.append((d['video'],(k,corr(d,'full'),corr(d,'sN'))))
    cnt=collections.Counter(u[1][0] for u in U)
    gaps=[]
    for k in range(4):
        V=[(v,x) for v,x in U if x[0]==k]
        if len(V)<10: gaps.append(None); continue
        gaps.append(vboot(V,lambda v:100*(np.mean([x[1] for x in v])-np.mean([x[2] for x in v]))))
    def phi(v):
        g0=[x for x in v if x[0]==0]; g1=[x for x in v if x[0]>=1]
        if not g0 or not g1: return np.nan
        gp=lambda w:np.mean([x[1]-x[2] for x in w])
        pf=np.mean([x[1] for x in g1]); w=np.mean([x[0]/(1+x[0]) for x in g1])
        return 100*(gp(g1)-gp(g0))/(pf*w)
    P('[%s] n=%d (gt present in video) k counts %s | gap full-sN by k: %s | phi (pp of questions losing time binding) %s'%(
        nm,len(U),dict(sorted(cnt.items())),' ; '.join('k=%d %s'%(k,f1(g)) for k,g in enumerate(gaps) if g),f1(vboot(U,phi))))
# ---------- 7 fix estimate per bucket ----------
P('\n## 7 per bucket: how many questions a time channel could touch')
BKS=['D1','D2','lost1a','lost1b','lost1c','lost?','noise','unk','A_right']
for bk in BKS:
    pop=[d for d in rows if d['bk']==bk]
    wc=[]; 
    for d in pop:
        Fo=d['F']; p=pred(d,'sN')
        ok= Fo is not None and p is not None and p!=d['gt'] and Fo[p] is not None and Fo[p]['outonly']==1 and Fo[d['gt']] is not None and Fo[d['gt']]['inn']==1
        wc.append(ok)
    un=sum(1 for d,w in zip(pop,wc) if d['clock'] or w)
    P('%-7s n=%3d | clock(q) %d clock-opt %d | dir-tag %d | store chose other-time content while gt content is in span %d | union clock or that %d | nb>0 among clock %d'%(
        bk,len(pop),sum(d['qclk'] for d in pop),sum(d['oclk'] for d in pop),sum(d['dirtag'] for d in pop),sum(wc),un,sum(1 for d in pop if d['clock'] and (d['nb'] or 0)>0)))
for bk in ('D1','D2'):
    pop=[d for d in rows if d['bk']==bk and d['clock']]
    P('%s clock questions n=%d: right under sN %d sG %d deltas %d window %d rand %d nN %d oN %d'%(bk,len(pop),*[sum(corr(d,k)==1 for d in pop) for k in ('sN','sG','deltas','window','rand','nN','oN')]))
# ---------- 8 power ----------
P('\n## 8 power on clock(any) and clock(q) subsets: paired accuracy differences in questions; MDE80 = half-width * 2.8/1.96')
for flag in ('clock','qclk'):
    pop=[d for d in rows if d[flag]]
    for a,b in (('sG','sN'),('r22','sN'),('r22','sG'),('rand','sN'),('deltas','sN'),('full','sN')):
        U=[(d['video'],corr(d,a)-corr(d,b)) for d in pop if corr(d,a) is not None and corr(d,b) is not None]
        e=vboot(U,lambda v:float(np.sum(v))); hw=(e[2]-e[1])/2
        e2=vboot(U,lambda v:100*float(np.mean(v)))
        P('[%s] %s-%s n=%d diff %+d q [%+.0f,%+.0f] (%s pp) discordant %d | MDE80 ~ %.1f q'%(flag,a,b,len(U),e[0],e[1],e[2],f1(e2),sum(u[1]!=0 for u in U),hw*2.8/1.96))
    for a,b in (('sG','sN'),('r22','sG'),('full','sN'),('full','sG')):
        U=[(d['video'],margin(d,a)-margin(d,b)) for d in pop if margin(d,a) is not None and margin(d,b) is not None]
        e=vboot(U,lambda v:float(np.mean(v)))
        P('[%s] gt-margin %s-%s n=%d mean %+.3f [%+.3f,%+.3f] sd %.3f'%(flag,a,b,len(U),*e,np.std([u[1] for u in U])))
# ---------- 9 GPU subset for a <=2 GPU-h test ----------
P('\n## 9 smallest GPU subset: videos with clock questions, shortest-first / most lost-bucket clock questions per hour')
st=[x for (cnd,nm),xs in vt.items() if cnd=='store' and nm.startswith('store_use') for x in xs]
spc=sum(x['sec_stream'] for x in st)/sum(x['chunks'] for x in st); P('store stream sec/chunk %.4f from %d video rows'%(spc,len(st)))
byv=collections.defaultdict(list)
for d in rows: byv[d['video']].append(d)
V=[]
for v,ds in byv.items():
    dur=max(d['dur'] for d in ds); nc=sum(d['clock'] for d in ds); nl=sum(d['clock'] and d['bk'].startswith('lost') for d in ds)
    if nc: V.append((v,dur,nc,nl,len(ds)))
P('videos with clock questions %d, total hours %.1f, clock q %d, lost-bucket clock q %d, est stream GPU-h %.2f'%(len(V),sum(x[1] for x in V)/3600,sum(x[2] for x in V),sum(x[3] for x in V),sum(x[1] for x in V)*spc/3600))
for nm,key in (('clock q per hour',lambda x:-x[2]/x[1]),('lost-bucket clock q per hour',lambda x:(-x[3]/x[1],-x[2]/x[1]))):
    acc=0; sel=[]
    for x in sorted(V,key=key):
        if (acc+x[1]*spc)/3600>1.5: continue
        acc+=x[1]*spc; sel.append(x)
    P('[%s] 1.5 GPU-h streaming budget: videos %d hours %.1f clock q %d lost-bucket clock q %d all q %d'%(nm,len(sel),sum(x[1] for x in sel)/3600,sum(x[2] for x in sel),sum(x[3] for x in sel),sum(x[4] for x in sel)))
    json.dump([x[0] for x in sel],open(OB+'/analysis_ideation12/gate_ww/subset_%s.json'%('clockrate' if 'lost' not in nm else 'lostrate'),'w'))
json.dump([{k:v for k,v in d.items() if k not in ('F','Fu') and not k.startswith('lg_')} for d in rows],open(OB+'/analysis_ideation12/gate_ww/ww_rows.json','w'))
P('done')

