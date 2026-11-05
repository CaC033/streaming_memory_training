
import json, glob, collections, os, numpy as np
np.random.seed(0)
Q={}
for line in open('data/lvb_full_stream.jsonl'):
    d=json.loads(line); Q[d['id']]=d
D=collections.defaultdict(dict)
for f in [p for p in glob.glob("results/lvb_stateswap/**/*.jsonl", recursive=True) if os.path.isfile(p)]:
    donor = 'donor_' if 'donor_' in f.split('/')[-1] else ''
    for line in open(f):
        try: d=json.loads(line)
        except: continue
        if d.get('kind')!='q': continue
        D[donor+d['reading']][d['id']]=d
keys=list(D.keys()); common=set.intersection(*[set(D[k]) for k in keys]); ids=sorted(common)
has_ev=[i for i in ids if 'ev_b' in Q[i]]
age={i: Q[i]['realtime']-Q[i]['ev_b'] for i in has_ev}
vid={i:D[keys[0]][i]['video'] for i in ids}
print('readings', keys); print('common', len(ids), 'with evidence', len(has_ev), 'videos', len(set(vid.values())))
bins=[(0,60),(60,300),(300,900),(900,1800),(1800,3600),(3600,1e9)]
def paired(kA,kB,ii):
    byv=collections.defaultdict(list)
    for i in ii: byv[vid[i]].append(D[kA][i]['correct']-D[kB][i]['correct'])
    vs=list(byv); s=np.array([sum(byv[v]) for v in vs]); n=np.array([len(byv[v]) for v in vs]); bs=[]
    for _ in range(2000):
        k=np.random.randint(0,len(vs),len(vs)); bs.append(s[k].sum()/n[k].sum())
    return 100*s.sum()/n.sum(), 100*np.percentile(bs,2.5), 100*np.percentile(bs,97.5)
for lo,hi in bins:
    ii=[i for i in has_ev if lo<=age[i]<hi]
    r=[]
    for a,b in [('main','other_state'),('main','state_reset'),('main','no_store'),('other_state','no_store_other_state')]:
        if len(ii)>=5: m,l,h=paired(a,b,ii); r.append(f'{a}-{b} {m:+.1f} [{l:+.1f},{h:+.1f}]')
    print(f'age {lo:.0f}-{hi if hi<1e9 else 99999:.0f}s n={len(ii)} videos={len(set(vid[i] for i in ii))}: '+' ; '.join(r))

