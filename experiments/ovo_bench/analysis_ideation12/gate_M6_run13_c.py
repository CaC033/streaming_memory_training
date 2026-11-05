
# gate_M6_run13_c.py -- answers to the opposing review (d2-only resolution diff, subset power on manual labels, drop dominant video)
import json, collections, numpy as np
A='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation12/'
R={r['id']:r for r in json.load(open(A+'gate_M6_rows.json'))}
rng=np.random.default_rng(7)
for lab,sel in [('strict d2',lambda r:r['strict'] and r['b']=='d2'),('broad d2',lambda r:r['broad'] and r['b']=='d2')]:
    rr=[r for r in R.values() if sel(r) and r.get('lr_gt_hit') is not None]
    print(f'(4) {lab}: n={len(rr)} hi-res gt_hit {sum(r["gt_hit"] for r in rr)} low-res {sum(r["lr_gt_hit"] for r in rr)} paired diff {100*np.mean([int(r["gt_hit"])-int(r["lr_gt_hit"]) for r in rr]):+.1f} pts')
lab={3982:'locate',4009:'derived',5256:'locate',4092:'read',3787:'maybe',4021:'locate',4765:'locate',3941:'read',4011:'locate',1896:'read',4007:'read',3939:'no',3935:'derived',5257:'read',3632:'maybe',
     916:'no',3539:'no',3630:'no',3928:'no',3930:'read',3931:'read',4010:'derived',4015:'derived',4026:'derived',4027:'derived',4086:'no',4145:'no',4151:'maybe',4178:'read',4307:'no',4325:'no',4337:'maybe'}
def power(ids,gain,base=0.08,sims=400,B=300):
    vids=collections.defaultdict(list)
    for i in ids: vids[R[i]['video']].append(i)
    vs=list(vids); ok=[]
    for _ in range(sims):
        a={i:int(rng.random()<base) for i in ids}; b={i:int(rng.random()<base+gain) for i in ids}
        arr=[np.array([b[i]-a[i] for i in vids[v]]) for v in vs]
        bs=[np.concatenate([arr[k] for k in rng.integers(0,len(vs),len(vs))]).mean() for _ in range(B)]
        ok.append(np.percentile(bs,2.5)>0)
    return np.mean(ok),len(vs)
for g in [('read',),('read','derived'),('read','derived','maybe')]:
    ids=[i for i,v in lab.items() if v in g]
    for gain in (0.2,0.3,0.5):
        p,nv=power(ids,gain); print(f'(3) subset {"+".join(g)} n={len(ids)} videos={nv}: true gain +{int(100*gain)} pts -> power {p:.2f}')
    ids2=[i for i in ids if R[i]['video']!='JlrzSvCsIjE']
    print(f'(6) {"+".join(g)} without JlrzSvCsIjE: {len(ids2)} questions in {len(set(R[i]["video"] for i in ids2))} videos -> ceiling {100*len(ids2)/1549:.2f} pts of 1549')
# all wrong strict-overlay questions in any bucket (upper bound if the method also helped lost / d1 / 2? / noise)
w=[r for r in R.values() if r['strict'] and r['b']!='right']
print(f'(2) strict overlay questions wrong under store A in any bucket: {len(w)} -> {100*len(w)/1549:.2f} pts; by bucket', dict(collections.Counter(r['b'] for r in w)))

