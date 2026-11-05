
# gate_M6_run13.py  -- M6 feasibility gate (CPU). Frozen rule written before any count was looked at.
import json, glob, re, random, collections, numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
random.seed(13); rng=np.random.default_rng(13)
rows={r['id']:r for r in json.load(open(E+'/ovo_bench/analysis_ideation12/err_rows.json'))}
Q={}
for l in open(E+'/ovo_bench/data/lvb_full_stream.jsonl'):
    d=json.loads(l); Q[d['id']]=d
def bucket(r):
    if r['A']==1: return 'right'
    if r['stable']==0: return 'noise'
    if r['F']==1: return 'lost'
    if r['EV'] is None: return '2?'
    return 'd1' if r['EV']==1 else 'd2'
EVr={}
for f in glob.glob(E+'/memory_splice/results/lvb_evonly/p*.jsonl'):
    for l in open(f):
        x=json.loads(l); gt='ABCDEFGH'.index(x['answer'])
        EVr[int(x['uid'])]={k:int(np.argmax(v)==gt) for k,v in x['res'].items()}
def loadcap(d):
    CAP={}
    for f in glob.glob(E+'/memory_splice/results/'+d+'/*.json'):
        try: x=json.load(open(f))
        except Exception: continue
        if x.get('captions'): CAP[x['video']]=(x['chunk_times'],x['captions'])
    return CAP
HR=loadcap('lvb_cap_hr'); LR=loadcap('lvb_cap')
# ---------------- frozen rule ----------------
QT1=re.compile(r"\b(scoreboard|score|scores|scored|scoreline|clock|timer|countdown|caption|captions|subtitle|subtitles|on-screen|on screen|the screen|sign|signs|signboard|banner|headline|ticker|text|written|writes|word|words|says|label|labeled|logo|displayed|displays|display|appears in|appears on|shown on|printed|jersey number|number on)\b", re.I)
QT2=re.compile(r"\b(points?|lead|leading|km/h|mph|speed|laps?|percent|percentage|statistics?|ranking|ranked|rank|goals?|sets?|games?)\b|%", re.I)
CT=re.compile(r"\b(scoreboard|score|scores|scoreline|on-screen|on screen|text|texts|caption|captions|subtitle|subtitles|reads|reading|displays|displayed|displaying|written|sign|banner|logo|title|overlay|graphic|graphics|ticker|headline|timer|clock)\b|\b\d+\s*[-:]\s*\d+\b", re.I)
def norm(s): return re.sub(r'[^a-z0-9 ]',' ',s.lower())
STOP={'the','and','with','from','that','this','for','are','was','his','her','its','they','them','a','an','of','to','in','on','at','is'}
def toks(s):
    return [t for t in norm(s).split() if (any(ch.isdigit() for ch in t)) or (len(t)>2 and t not in STOP)]
def hit(text,s):
    tt=toks(s); words=set(norm(text).split())
    return bool(tt) and all(t in words for t in tt)
def win(CAP,v,a,b,shift=None):
    if v not in CAP: return None
    times,caps=CAP[v]
    if shift is not None: a,b=a+shift,b+shift
    a,b=a-8,b+8
    t=[c for (t0,t1),c in zip(times,caps) if t1>=a and t0<=b]
    return ' | '.join(t) if t else None
out=collections.defaultdict(list)
recs=[]
for i,r in rows.items():
    q=Q[i]; v=q['video_rel']; b=bucket(r)
    capw=win(HR,v,q['ev_a'],q['ev_b']) if q.get('ev_a') is not None else None
    qs=q['question']
    q1=bool(QT1.search(qs)); q2=bool(QT2.search(qs)); c=bool(capw and CT.search(capw))
    rec=dict(id=i,video=v,b=b,task=q['task'],q1=q1,q2=q2,c=c,hascap=capw is not None,strict=q1 and c,broad=(q1 or q2) and c)
    if capw:
        rec['gt_hit']=hit(capw,q['options'][q['gt']]); wr=[hit(capw,o) for j,o in enumerate(q['options']) if j!=q['gt']]
        rec['wr_hit']=float(np.mean(wr)); rec['disc']=rec['gt_hit'] and not any(wr); rec['any_wr']=any(wr)
        # time-shift control: same width window at random other time in same video (>=120 s away)
        dur=q['duration']; span=q['ev_b']-q['ev_a']; ok=False
        for _ in range(20):
            s0=random.uniform(0,max(1,dur-span)); 
            if abs(s0-q['ev_a'])>=120: ok=True; break
        sw=win(HR,v,s0,s0+span) if ok else None
        rec['shift_gt_hit']=hit(sw,q['options'][q['gt']]) if sw else None
        lw=win(LR,v,q['ev_a'],q['ev_b'])
        rec['lr_gt_hit']=hit(lw,q['options'][q['gt']]) if lw else None
        rec['lr_any_wr']=any(hit(lw,o) for j,o in enumerate(q['options']) if j!=q['gt']) if lw else None
    ev=EVr.get(i,{})
    rec['ev1']=ev.get('evidence only, 1 fps, 320x240'); rec['ev2']=ev.get('evidence only, 2 fps, 448x336'); rec['qo']=ev.get('question only')
    rec['F']=r['F']; rec['A']=r['A']
    recs.append(rec)
json.dump(recs,open(E+'/ovo_bench/analysis_ideation12/gate_M6_rows.json','w'))
P=print
P('videos with hi-res captions', len(HR), 'low-res captions', len(LR), 'questions', len(recs), 'with hi-res caption window', sum(r['hascap'] for r in recs))
P('\n== counts by bucket: question-rule T1 / T1&caption (strict) / (T1|T2)&caption (broad) ==')
for b in ['right','noise','lost','d1','d2','2?']:
    rr=[r for r in recs if r['b']==b]
    P(f"{b:6s} n={len(rr):4d}  Q_T1={sum(r['q1'] for r in rr):3d}  strict={sum(r['strict'] for r in rr):3d}  broad={sum(r['broad'] for r in rr):3d}")
P('all    n=%d strict=%d broad=%d'%(len(recs),sum(r['strict'] for r in recs),sum(r['broad'] for r in recs)))
def fr(rr,k):
    x=[r[k] for r in rr if r.get(k) is not None]; return f"{sum(x)}/{len(x)} ({100*np.mean(x):.0f}%)" if x else 'na'
def mean(rr,k):
    x=[r[k] for r in rr if r.get(k) is not None]; return f"{100*np.mean(x):.0f}%" if x else 'na'
for lab,sel in [('strict',lambda r:r['strict']),('broad',lambda r:r['broad']),('non-overlay(not broad, has cap)',lambda r:not r['broad'] and r['hascap'])]:
    P(f'\n== {lab}: hi-res caption reads answer ==')
    for b in ['d2','d1','lost','right','all']:
        rr=[r for r in recs if sel(r) and r['hascap'] and (b=='all' or r['b']==b)]
        P(f"{b:5s} n={len(rr):4d} gt_hit {fr(rr,'gt_hit')}  wrong-option mean hit {mean(rr,'wr_hit')}  disc(gt only) {fr(rr,'disc')}  shifted-window gt_hit {fr(rr,'shift_gt_hit')}  lowres(320) gt_hit {fr(rr,'lr_gt_hit')}  lowres disc {fr([r for r in rr if r.get('lr_gt_hit') is not None and not r.get('lr_any_wr')],'lr_gt_hit')}")
P('\n== evidence-only accuracy (76-video subset) ==')
for lab,sel in [('strict',lambda r:r['strict']),('broad',lambda r:r['broad']),('non-broad',lambda r:not r['broad'])]:
    for b in ['d2','all']:
        rr=[r for r in recs if sel(r) and r['ev1'] is not None and (b=='all' or r['b']==b)]
        P(f"{lab:9s} {b:4s} n={len(rr):4d} ev 1fps320 {fr(rr,'ev1')}  ev 2fps448 {fr(rr,'ev2')}  question-only {fr(rr,'qo')}  fullKV {fr(rr,'F')}  storeA {fr(rr,'A')}")
# ---- ceiling: d2 overlay questions that hi-res reads discriminatively AND are still wrong at 2 fps 448
for lab,sel in [('strict',lambda r:r['strict']),('broad',lambda r:r['broad'])]:
    d2=[r for r in recs if sel(r) and r['b']=='d2']
    c1=[r for r in d2 if r.get('disc')]
    c2=[r for r in c1 if r['ev2']!=1]
    P(f'\nceiling {lab}: d2 overlay {len(d2)}; hi-res reads gt and no wrong option {len(c1)}; of these not already solved at 2fps448 evidence-only {len(c2)} -> max +{100*len(c2)/1549:.2f} pts on 1549; videos {len(set(r["video"] for r in c2))}')
# ---- power: video-clustered bootstrap
def cboot(rr,fa,fb,B=4000):
    byv=collections.defaultdict(list)
    for r in rr: byv[r['video']].append(fa(r)-fb(r))
    vs=list(byv); arr=[np.array(byv[v]) for v in vs]
    est=np.sum(np.concatenate(arr))/len(rr); bs=[]
    for _ in range(B):
        idx=rng.integers(0,len(vs),len(vs)); x=np.concatenate([arr[k] for k in idx]); bs.append(x.mean())
    lo,hi=np.percentile(bs,[2.5,97.5]); return est,lo,hi,len(vs),(hi-lo)/2
for lab,sel in [('strict',lambda r:r['strict']),('broad',lambda r:r['broad'])]:
    rr=[r for r in recs if sel(r) and r['ev1'] is not None and r['ev2'] is not None]
    e,lo,hi,nv,hw=cboot(rr,lambda r:r['ev2'],lambda r:r['ev1'])
    P(f'paired 2fps448 - 1fps320 evidence-only on {lab} overlay (all buckets): n={len(rr)} videos={nv} diff {100*e:+.1f} [{100*lo:+.1f},{100*hi:+.1f}] halfwidth {100*hw:.1f} -> MDE(80% power) ~ {100*hw*2.8/1.96:.1f} pts')
    rn=[r for r in recs if not r['broad'] and r['ev1'] is not None and r['ev2'] is not None]
    e2,lo2,hi2,_,_=cboot(rn,lambda r:r['ev2'],lambda r:r['ev1'])
    P(f'   same on non-overlay: n={len(rn)} diff {100*e2:+.1f} [{100*lo2:+.1f},{100*hi2:+.1f}]')
# MDE on the d2 overlay subset itself, using noise flips: store A three runs disagree rate as discordance proxy
for lab,sel in [('strict',lambda r:r['strict']),('broad',lambda r:r['broad'])]:
    d2=[r for r in recs if sel(r) and r['b']=='d2']
    n=len(d2); nv=len(set(r['video'] for r in d2))
    for p in (0.10,0.20,0.30):
        # simulate: arm B flips p of items to right, arm A flips p0=0.08 (regression-to-mean noise), clustered by video
        hws=[]
        vids=collections.defaultdict(list)
        for r in d2: vids[r['video']].append(r)
        vs=list(vids)
        for _ in range(300):
            a={r['id']:int(rng.random()<0.08) for r in d2}; bb={r['id']:int(rng.random()<0.08+p) for r in d2}
            arr=[np.array([bb[r['id']]-a[r['id']] for r in vids[v]]) for v in vs]
            bs=[np.concatenate([arr[k] for k in rng.integers(0,len(vs),len(vs))]).mean() for _ in range(200)]
            hws.append(np.percentile(bs,2.5)>0)
        P(f'{lab} d2 n={n} videos={nv}: true gain +{int(100*p)} pts (base 8% noise) -> power {np.mean(hws):.2f}')
# audit sample for manual reading
aud=[r for r in recs if r['strict'] and r['b']=='d2']
random.shuffle(aud)
P('\n== audit sample: strict d2 (up to 30) ==')
for r in aud[:30]:
    q=Q[r['id']]; w=win(HR,r['video'],q['ev_a'],q['ev_b']) or ''
    m=[mm.start() for mm in CT.finditer(w)][:1]; s=max(0,(m[0] if m else 0)-120)
    P(f"#{r['id']} [{r['task']}] Q: {q['question']} | GT: {q['options'][q['gt']]} | WRONG: {[o for j,o in enumerate(q['options']) if j!=q['gt']]} | gt_hit {r.get('gt_hit')} disc {r.get('disc')} ev2 {r['ev2']} | CAP: ...{w[s:s+300]}")

