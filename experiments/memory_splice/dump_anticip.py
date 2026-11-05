import sys
MAXSPAN=float(sys.argv[1]) if len(sys.argv)>1 else 60

import json,re,math,collections,random
import numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
Q=[json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]
byv=collections.defaultdict(list)
for q in Q: byv[q['video']].append(q)
STOP=set('a an the of in on at to for with by from and or is are was were be been being this that these those it its his her their there here as while into onto over under after before during then than also some any all each both other another one two three four five several various which who whom what when where why how does did do has have had not no can could would should will may might must very more most less such own only just video scene shows shown appears seen captures captured image frame clip moment while showing displayed display'.split())
def words(s): return [w for w in re.findall(r"[a-z0-9]+",s.lower()) if w not in STOP and len(w)>2]
V=sorted(byv); data={}
for v in V:
    C=json.load(open(f'results/lvb_cap/{v}.json')); T=C['chunk_times']; caps=C['captions']
    ev=[(min(float(q['a']),float(q['b'])),max(float(q['a']),float(q['b']))) for q in byv[v] if abs(float(q['b'])-float(q['a']))<=MAXSPAN]
    y=np.array([int(any(t1>a and t0<b+1e-9 for a,b in ev)) for t0,t1 in T])
    data[v]=dict(T=T,caps=caps,y=y,W=[set(words(c)) for c in caps])
# document frequency per video (for leave-one-video-out rarity)
dfv={v:collections.Counter(w for W in data[v]['W'] for w in W) for v in V}
tot=collections.Counter(); 
for v in V: tot.update({w:1 for w in dfv[v]})   # number of videos containing word
NV=len(V)
def feats(v):
    d=data[v]; F=[]; seen=collections.Counter(); prevW=set()
    for k,(c,W) in enumerate(zip(d['caps'],d['W'])):
        caps_words=re.findall(r"\b[A-Z][a-zA-Z]+",c)[1:]
        digits=len(re.findall(r"\d+",c)); quote=int('"' in c or '“' in c)
        nov_prev=1-len(W&prevW)/max(1,len(W|prevW))
        nov_all=sum(1 for w in W if seen[w]==0)/max(1,len(W))
        other_df=[ (tot[w]-(1 if dfv[v][w] else 0)) for w in W]
        rar=np.mean([math.log((NV)/(1+x)) for x in other_df]) if W else 0
        inv=np.mean([dfv[v][w] for w in W])/len(d['W']) if W else 0   # within-video frequency
        t=d['T'][k][0]/3600.0
        F.append([len(c.split()),len(caps_words),digits,quote,nov_prev,nov_all,rar,inv,t])
        for w in W: seen[w]+=1
        prevW=W
    return np.array(F,float)
NAMES=['caption_words','capitalised_words','digit_groups','has_quote','novelty_vs_prev','new_words_share','corpus_rarity','within_video_freq','hours_into_video']
X={v:feats(v) for v in V}
def auroc(s,y):
    s=np.asarray(s); y=np.asarray(y); o=np.argsort(s,kind='mergesort'); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    # average ranks for ties
    _,inv,cnt=np.unique(s,return_inverse=True,return_counts=True); sums=np.zeros(len(cnt)); np.add.at(sums,inv,r); r=sums[inv]/cnt[inv]
    npos=y.sum(); nneg=len(y)-npos
    return (r[y==1].sum()-npos*(npos+1)/2)/(npos*nneg) if npos and nneg else float('nan')
Y=np.concatenate([data[v]['y'] for v in V]); XA=np.concatenate([X[v] for v in V])
spans=[abs(float(q['b'])-float(q['a'])) for q in Q]
out={'maxspan':MAXSPAN,'n_questions_used':sum(1 for s_ in spans if s_<=MAXSPAN),'span_quantiles_s':[round(float(np.quantile(spans,p)),1) for p in (0.25,0.5,0.75,0.9)],'n_chunks':int(len(Y)),'positive_rate':round(float(Y.mean()),4),'n_videos':NV}
out['single_feature_auroc_pooled']={n:round(float(auroc(XA[:,i],Y)),3) for i,n in enumerate(NAMES)}
# within-video AUROC (removes between-video differences): mean over videos
def wv(i): return round(float(np.nanmean([auroc(X[v][:,i],data[v]['y']) for v in V])),3)
out['single_feature_auroc_within_video_mean']={n:wv(i) for i,n in enumerate(NAMES)}
# leave-one-video-out logistic regression (numpy, L2), features standardised per video (z within video) + raw
def zv(A): return (A-A.mean(0))/(A.std(0)+1e-6)
def fit(A,y,l2=1.0,it=400,lr=0.1):
    w=np.zeros(A.shape[1]); b=0.0
    pw=(len(y)-y.sum())/max(1,y.sum())
    for _ in range(it):
        p=1/(1+np.exp(-(A@w+b))); g=(p-y)*np.where(y==1,pw,1.0)
        w-=lr*(A.T@g/len(y)+l2*w/len(y)); b-=lr*g.mean()
    return w,b
scores={}
for v in V:
    tr=[u for u in V if u!=v]; A=np.concatenate([zv(X[u]) for u in tr]); y=np.concatenate([data[u]['y'] for u in tr])
    w,b=fit(A,y); scores[v]=zv(X[v])@w+b
import os
os.makedirs('results/lvb_boost3',exist_ok=True)
json.dump({'maxspan':MAXSPAN,'n_questions_used':out['n_questions_used'],'positive_rate':out['positive_rate'],'scores':{v:[round(float(s_),4) for s_ in scores[v]] for v in V}},open('results/lvb_boost3/anticip_scores.json','w'))
print('dumped',len(V),'videos; AUROC pooled',round(float(auroc(np.concatenate([scores[v] for v in V]),Y)),3))
