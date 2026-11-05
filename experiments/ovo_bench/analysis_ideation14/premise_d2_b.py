# premise_d2_b.py — occurrence-table premise (M2 idea 4 / M1 idea 3 proxy / clonal counters) on r31 per-second embeddings.
# Rules fixed before outputs: per video L2-normalise per-second mean embedding, PCA-64 from 2000 random seconds, k-means (k=32,128; 25 iters, seed 0).
# Within [ev_a, ev_b] each prototype's occurrences = runs of seconds assigned to it, runs separated by gap >= 3 s merged as one if gap < 3 s.
# hit(o) = some prototype has occurrence count == option number o. Premise stat = hit(gt) - mean hit(wrong options); video bootstrap.
# Also: dominant prototype (most seconds in span) -> option nearest its count == gt ? (chance 25%)
import json,re,glob,os,collections,numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'; H=os.path.dirname(os.path.abspath(__file__))
out=sorted(json.load(open(H+'/count_caps.json')),key=lambda o:o['v'])
Q={}
for l in open(E+'/ovo_bench/data/lvb_full_stream.jsonl'):
    q=json.loads(l); Q[q['id']]=q
rng=np.random.default_rng(13)
def km(X,k,it=25,seed=0):
    r=np.random.default_rng(seed); C=X[r.choice(len(X),k,replace=False)]
    for _ in range(it):
        a=np.argmax(X@C.T,1)
        for j in range(k):
            m=a==j
            if m.any(): c=X[m].mean(0); C[j]=c/ (np.linalg.norm(c)+1e-9)
    return np.argmax(X@C.T,1)
def runs(lab,p,gap=3):
    idx=np.where(lab==p)[0]
    if len(idx)==0: return 0
    return 1+int((np.diff(idx)>=gap).sum())
cache={}
res=collections.defaultdict(list)
for o in out:
    q=Q[o['id']]; v=o['v']; f=E+'/ovo_bench/results/r31/feat/%s.npz'%v
    if not os.path.exists(f): continue
    if v not in cache:
        X=np.load(f)['mean'].astype(np.float32); X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-9
        mu=X.mean(0); S=X[rng.choice(len(X),min(2000,len(X)),replace=False)]-mu
        _,_,Vt=np.linalg.svd(S,full_matrices=False); Z=(X-mu)@Vt[:64].T; Z/=np.linalg.norm(Z,axis=1,keepdims=True)+1e-9
        cache={v:{k:km(Z,k) for k in (32,128)}}
    a,b=int(q['ev_a']),int(q['ev_b'])+1
    for k in (32,128):
        lab=cache[v][k][a:b]
        if len(lab)==0: continue
        cnt={p:runs(lab,p) for p in set(lab.tolist())}
        hits=[int(any(c==n for c in cnt.values())) for n in o['opts']]
        g=q['gt']; hw=np.mean([h for j,h in enumerate(hits) if j!=g])
        dom=collections.Counter(lab.tolist()).most_common(1)[0][0]; dc=cnt[dom]
        near=int(np.argmin([abs(n-dc) for n in o['opts']]))
        allc=sorted(cnt.values(),reverse=True)
        res[(k,o['kind'],o['bk'])].append(dict(v=v,id=o['id'],hg=hits[g],hw=hw,dom=int(near==g),span=b-a,gt=o['opts'][g],dc=dc,top=allc[:5]))
def vb(U):
    vids=sorted(set(u[0] for u in U)); by=collections.defaultdict(list)
    for v,x in U: by[v].append(x)
    bs=[np.mean([x for j in rng.choice(len(vids),len(vids)) for x in by[vids[j]]]) for _ in range(2000)]
    return np.mean([x for _,x in U]),*np.percentile(bs,[2.5,97.5])
for key,xs in sorted(res.items()):
    U=[(x['v'],x['hg']-x['hw']) for x in xs]
    e=vb(U)
    print('k=%d %-20s %s n=%d videos=%d | hit(gt) %.2f hit(wrong) %.2f diff %+.2f [%+.2f, %+.2f] | dominant-prototype nearest option==gt %d/%d | median span %ds'%(
        key[0],key[1],key[2],len(xs),len(set(x['v'] for x in xs)),np.mean([x['hg'] for x in xs]),np.mean([x['hw'] for x in xs]),*e,sum(x['dom'] for x in xs),len(xs),np.median([x['span'] for x in xs])))
for x in res[(32,'count_over_time','D2')]: print('  id',x['id'],'gt',x['gt'],'span',x['span'],'dominant count',x['dc'],'top counts',x['top'])

