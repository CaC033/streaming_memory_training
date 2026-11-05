
import json, glob, collections, os, random, numpy as np
random.seed(0); np.random.seed(0)
Q={}
for line in open('data/lvb_full_stream.jsonl'):
    d=json.loads(line); Q[d['id']]=d
byv=collections.defaultdict(list)
for i,d in Q.items():
    if d.get('ev_a') is not None and d.get('ev_b') is not None: byv[d['video_rel']].append(d)
print('videos with evidence', len(byv), 'questions', sum(len(v) for v in byv.values()))
# (2) pairwise evidence proximity within video: overlap or gap <= 120 s
obs=[]; exp=[]
for v,qs in byv.items():
    dur=qs[0]['duration']; n=len(qs)
    if n<2: continue
    cnt=0; tot=0
    for a in range(n):
        for b in range(a+1,n):
            tot+=1
            gap=max(qs[a]['ev_a'],qs[b]['ev_a'])-min(qs[a]['ev_b'],qs[b]['ev_b'])
            if gap<=120: cnt+=1
    obs.append(cnt/tot)
    # expectation under uniform placement with same span lengths
    L=[q['ev_b']-q['ev_a'] for q in qs]; c2=0; t2=0
    for _ in range(200):
        s=[random.uniform(0,max(dur-l,1)) for l in L]
        for a in range(n):
            for b in range(a+1,n):
                t2+=1; gap=max(s[a],s[b])-min(s[a]+L[a],s[b]+L[b])
                if gap<=120: c2+=1
    exp.append(c2/t2)
print(f'(card F2) share of question pairs with evidence overlapping or within 120 s: observed mean {np.mean(obs):.3f} median {np.median(obs):.3f}; uniform-placement expectation {np.mean(exp):.3f}; ratio {np.mean(obs)/np.mean(exp):.2f}')
# also: share of questions having at least one other question within 120 s
has=[]
for v,qs in byv.items():
    for a,qa in enumerate(qs):
        ok=any(max(qa['ev_a'],qb['ev_a'])-min(qa['ev_b'],qb['ev_b'])<=120 for b,qb in enumerate(qs) if b!=a)
        has.append(ok)
print(f'(card F2) questions with another question\'s evidence within 120 s: {np.mean(has):.3f} of {len(has)}')
# (7) evidence clustering per minute: Gini of per-minute evidence counts
def gini(x):
    x=np.sort(np.array(x,float)); n=len(x)
    if x.sum()==0: return 0
    return (2*np.sum((np.arange(1,n+1))*x)/(n*x.sum()))-(n+1)/n
g=[]; g_unif=[]
for v,qs in byv.items():
    dur=qs[0]['duration']; m=int(dur//60)+1
    cnt=np.zeros(m)
    for q in qs:
        for t in range(int(q['ev_a']//60), int(q['ev_b']//60)+1):
            if t<m: cnt[t]+=1
    g.append(gini(cnt))
    cu=np.zeros(m)
    for q in qs:
        s=random.uniform(0,dur); l=q['ev_b']-q['ev_a']
        for t in range(int(s//60), int((s+l)//60)+1):
            if t<m: cu[t]+=1
    g_unif.append(gini(cu))
print(f'(card F7) per-minute evidence-count Gini: median {np.median(g):.3f} (uniform-placement median {np.median(g_unif):.3f}); mean questions per video {np.mean([len(v) for v in byv.values()]):.1f}, mean minutes {np.mean([v[0]["duration"]/60 for v in byv.values()]):.0f}')
# (14) accuracy of visual-only store reading by evidence age (r22 main)
D={}
for f in glob.glob('results/r22/lvb_p*.jsonl'):
    for line in open(f):
        try: d=json.loads(line)
        except: continue
        if d.get('kind')=='q' and d.get('reading') in ('main','rec_m','other_m'):
            D.setdefault(d['reading'],{})[d['id']]=d
bins=[(0,60),(60,300),(300,900),(900,1800),(1800,3600),(3600,1e9)]
ids=[i for i in D['main'] if Q[i].get('ev_b') is not None]
age={i:Q[i]['realtime']-Q[i]['ev_b'] for i in ids}
for lo,hi in bins:
    ii=[i for i in ids if lo<=age[i]<hi]
    a=100*np.mean([D['main'][i]['correct'] for i in ii])
    jj=[i for i in ii if i in D['rec_m'] and i in D['other_m']]
    own=100*np.mean([D['rec_m'][i]['correct']-D['main'][i]['correct'] for i in jj]); oth=100*np.mean([D['other_m'][i]['correct']-D['main'][i]['correct'] for i in jj])
    print(f'(card F14/M1-3) age {lo:.0f}-{hi if hi<1e9 else 99999:.0f}s n={len(ii)}: visual-only acc {a:.1f}; own record - visual {own:+.1f}; other record - visual {oth:+.1f}; own-other {own-oth:+.1f} (n={len(jj)})')

