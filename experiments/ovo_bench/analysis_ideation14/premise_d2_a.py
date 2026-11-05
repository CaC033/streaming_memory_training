# premise_d2_a.py — run-14 premise checks (zero GPU). Rules fixed before outputs seen.
# reuses the loader of gate_ww/gate_whatwhen.py (exec of its header up to section 0)
import json,re,collections,sys,os,numpy as np
G='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation12/gate_ww/gate_whatwhen.py'
exec(open(G).read().split('# ---------- 0 code-level facts')[0])
H=os.path.dirname(os.path.abspath(__file__))
KIND={int(k):v for k,v in json.load(open(H+'/kind.json')).items()}
NW={w:i for i,w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}
NW.update({'thirty':30,'forty':40,'fifty':50,'a dozen':12,'dozen':12,'single':1,'once':1,'twice':2,'pair':2,'couple':2})
def num(t):
    t=t.lower().strip(); m=re.search(r'\d+',t)
    if m: return int(m.group())
    for w,v in NW.items():
        if re.search(r'\b'+w+r'\b',t): return v
    return None
def capnums(txt):
    txt=re.sub(r'\d+:\d+(:\d+)?','',txt); out=[int(x) for x in re.findall(r'\b\d{1,3}\b',txt)]
    for w,v in NW.items():
        out+= [v]*len(re.findall(r'\b'+w+r'\b',txt.lower()))
    return out
CAPT={}
for f in glob.glob(E+'/memory_splice/results/lvb_cap_hr/*.json'):
    dd=json.load(open(f)); CAPT[os.path.basename(f)[:-5]]=(np.array([(a+b)/2 for a,b in dd['chunk_times']]),dd['captions'])
R={d['id']:d for d in rows}
P('## A counting questions vs hi-res 16-s captions in [ev_a-16, ev_b+16] (proxy for per-block counts and for label audit)')
out=[]
for i,k in KIND.items():
    if k not in ('count_in_one_moment','count_over_time'): continue
    q=Q[i]; d=R[i]
    on=[num(o) for o in q['options']]
    if any(x is None for x in on) or q.get('ev_a') is None or q['video_rel'] not in CAPT: continue
    tc,cp=CAPT[q['video_rel']]; m=(tc>=q['ev_a']-16)&(tc<=q['ev_b']+16)
    cn=[x for j in np.where(m)[0] for x in capnums(cp[j])]
    g=on[q['gt']]; wr=[x for j,x in enumerate(on) if j!=q['gt']]
    out.append(dict(id=i,v=q['video_rel'],bk=d['bk'],kind=k,gt=g,opts=on,cn=cn,gt_in=int(g in cn),wr_in=int(any(x in cn for x in wr)),
        nchunks=int(m.sum()),pred_full=pred(d,'full'),pred_sN=pred(d,'sN')))
for bk in ('D2','D1'):
  for k in ('count_in_one_moment','count_over_time'):
    xs=[o for o in out if o['bk']==bk and o['kind']==k]
    if not xs: continue
    n=len(xs); a=sum(o['gt_in'] for o in xs); b=sum(o['wr_in'] for o in xs)
    nonz=[o for o in xs if any(c in o['opts'] for c in o['cn'])]
    P('%s %-20s n=%d | caption contains gt number %d | contains a wrong option number %d | any option number %d'%(bk,k,n,a,b,len(nonz)))
    # among questions whose captions contain exactly one option number: does it equal gt?
    one=[o for o in xs if len(set(c for c in o['cn'] if c in o['opts']))==1]
    P('   captions name exactly one option number: %d q; that number == gt %d; < gt %d; > gt %d'%(len(one),sum(o['gt'] in o['cn'] for o in one),
      sum([c for c in o['cn'] if c in o['opts']][0]<o['gt'] for o in one),sum([c for c in o['cn'] if c in o['opts']][0]>o['gt'] for o in one)))
    # model's wrong choice under full KV: below or above gt
    lo=sum(o['opts'][o['pred_full']]<o['gt'] for o in xs if o['pred_full'] is not None); hi_=sum(o['opts'][o['pred_full']]>o['gt'] for o in xs if o['pred_full'] is not None)
    rk=[sorted(o['opts']).index(o['gt']) for o in xs]
    P('   full-KV wrong choice below gt %d / above gt %d | gt rank among sorted options %s'%(lo,hi_,dict(collections.Counter(rk))))
json.dump(out,open(H+'/count_caps.json','w'))
P('\n## A2 sample for label-audit proxy (D2 in-moment count, first 12 by id): question | gt | captions in span')
for o in sorted([o for o in out if o['bk']=='D2'],key=lambda o:o['id'])[:40]:
    q=Q[o['id']]; tc,cp=CAPT[q['video_rel']]; m=np.where((tc>=q['ev_a']-16)&(tc<=q['ev_b']+16))[0]
    P('--- id %d %s [%s] span %s-%s opts %s gt %s | Q: %s'%(o['id'],o['kind'],q['video_rel'],q['ev_a'],q['ev_b'],o['opts'],o['gt'],q['question'][:160]))
    for j in m[:4]: P('    cap@%d: %s'%(tc[j],cp[j][:330]))
P('\n## B lure on difficulty 1 under full KV (chosen wrong vs unchosen wrong seen OUTSIDE the answer span, before question)')
for bk in ('D1','D2'):
  for cond in ('full','sN'):
    U=[]
    for d in rows:
        if d['bk']!=bk or d['F'] is None or pred(d,cond) is None or corr(d,cond): continue
        p=pred(d,cond); F=d['F']
        if F[p] is None: continue
        un=[F[j]['outonly'] for j in range(4) if j not in (p,d['gt']) and F[j] is not None]
        if not un: continue
        U.append((d['video'],F[p]['outonly']-np.mean(un)))
    if U: P('%s %s n=%d videos=%d lure(outonly) pp %s'%(bk,cond,len(U),len(set(u[0] for u in U)),f1(tuple(100*x for x in vboot(U,mean)))))
P('\n## C random retention vs store A (ungrouped, ovo-03) by task type, all 1549 and per bucket')
tasks=sorted(set(d['task'] for d in rows))
for t in tasks+['ALL']:
    U=[(d['video'],corr(d,'rand')-corr(d,'sN')) for d in rows if (t=='ALL' or d['task']==t) and corr(d,'rand') is not None and corr(d,'sN') is not None]
    P('%-28s n=%4d random - store A pp %s'%(t,len(U),f1(tuple(100*x for x in vboot(U,mean)))))
for bk in ('D2',):
  for t in tasks:
    U=[(d['video'],corr(d,'rand')) for d in rows if d['bk']==bk and d['task']==t and corr(d,'rand') is not None]
    if U: P('%s %-26s n=%d random retention correct %d (store A 0 by definition)'%(bk,t,len(U),sum(u[1] for u in U)))
U=[(d['video'],corr(d,'rand')) for d in rows if d['bk']=='D2' and corr(d,'rand') is not None]
P('D2 all n=%d random-correct %d'%(len(U),sum(u[1] for u in U)))

