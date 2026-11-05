import json, glob, sys, numpy as np, collections
L='ABCDE'; rng=np.random.default_rng(0); items={}
for f in sorted(glob.glob('results/evrt6/t*.jsonl')):
    for l in open(f):
        x=json.loads(l)
        for d,r in x['res'].items(): items.setdefault(f"{x['qid']}|{d}",(x['qid'],r,x['answer']))
items=list(items.values())
def boot(a,b):
    by=collections.defaultdict(list)
    for q,r,an in items:
        if a in r and b in r: by[q].append(float(np.argmax(r[a])==L.index(an))-float(np.argmax(r[b])==L.index(an)))
    ks=list(by); tot=np.array([sum(by[k]) for k in ks]); cnt=np.array([len(by[k]) for k in ks]); bs=[]
    for _ in range(2000): i=rng.integers(0,len(ks),len(ks)); bs.append(tot[i].sum()/cnt[i].sum())
    return f'{tot.sum()/cnt.sum():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]'
for u,raw in [('8 units','448'),('16 units','320')]:
    n='800' if u=='8 units' else '400'
    B=f'fine-tuned {n} samples, boundary merging, {u}'; T=f'fine-tuned {n} samples, fixed time, {u}'
    for s in ['memory',f'memory + raw {raw}',f'memory + raw {raw} without evidence details']: print(u,s,'boundary minus time',boot(f'{B}: {s}',f'{T}: {s}'))
    print(u,'memory + raw minus raw',raw,'(boundary)',boot(f'{B}: memory + raw {raw}',f'raw {raw}'))
    print(u,'memory + raw minus raw',raw,'without evidence (boundary)',boot(f'{B}: memory + raw {raw} without evidence details',f'raw {raw} without evidence details'))
print('raw 576 minus window', boot('raw 576','window only'))
