import json, glob, numpy as np, collections
L='ABCDE'; rng=np.random.default_rng(0); items=[]
for f in sorted(glob.glob('results/evrep/*.jsonl')):
    for l in open(f):
        x=json.loads(l)
        for d,r in x['res'].items(): items.append((x['qid'],r,x['answer']))
sm=lambda lp:(lambda p:p/p.sum())(np.exp(np.array(lp)))
kl=lambda p,q:float((p*(np.log(p+1e-9)-np.log(q+1e-9))).sum())
def boot(a,b,key):
    by=collections.defaultdict(list)
    for qid,r,an in items:
        if a in r and b in r:
            f=lambda c:float(int(np.argmax(r[c]['lp']))==L.index(an)) if key=='acc' else kl(sm(r['full']['lp']),sm(r[c]['lp']))
            by[qid].append(f(a)-f(b))
    ks=list(by); tot=np.array([sum(by[k]) for k in ks]); cnt=np.array([len(by[k]) for k in ks]); bs=[]
    for _ in range(2000): i=rng.integers(0,len(ks),len(ks)); bs.append(tot[i].sum()/cnt[i].sum())
    return f'{tot.sum()/cnt.sum():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]'
for B in [128,256,512,1024]:
    a=f'{B}: most-used groups, similarity 0.8, counted'; b=f'{B}: most-used groups, similarity 0.8, counted once'
    print(B,'counted minus counted once: acc',boot(a,b,'acc'),'| KL',boot(a,b,'kl'))
a='all evicted as representatives, similarity 0.8'; b='all evicted as representatives, similarity 0.8, each counted once'
print('all, 0.8: counted minus once: acc',boot(a,b,'acc'),'| KL',boot(a,b,'kl'))
