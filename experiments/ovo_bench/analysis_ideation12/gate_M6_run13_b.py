
# gate_M6_run13_b.py -- resolution vs overlay reading, persistence, full-set MDE, manual audit tally
import json, glob, re, random, collections, numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'; A=E+'/ovo_bench/analysis_ideation12/'
rng=np.random.default_rng(13); random.seed(13)
R={r['id']:r for r in json.load(open(A+'gate_M6_rows.json'))}
Q={}
for l in open(E+'/ovo_bench/data/lvb_full_stream.jsonl'):
    d=json.loads(l); Q[d['id']]=d
def cboot(pairs,B=4000):
    byv=collections.defaultdict(list)
    for v,x in pairs: byv[v].append(x)
    vs=list(byv); arr=[np.array(byv[v],float) for v in vs]; est=np.concatenate(arr).mean(); bs=[]
    for _ in range(B): bs.append(np.concatenate([arr[k] for k in rng.integers(0,len(vs),len(vs))]).mean())
    lo,hi=np.percentile(bs,[2.5,97.5]); return est,lo,hi,len(vs)
P=print
# (a) paired hi-res vs low-res caption reads the gt option
for lab,sel in [('strict overlay',lambda r:r['strict']),('broad overlay',lambda r:r['broad']),('non-overlay',lambda r:not r['broad'])]:
    rr=[r for r in R.values() if sel(r) and r.get('gt_hit') is not None and r.get('lr_gt_hit') is not None]
    e,lo,hi,nv=cboot([(r['video'],int(r['gt_hit'])-int(r['lr_gt_hit'])) for r in rr])
    P(f'(a) {lab}: n={len(rr)} videos={nv} hi-res gt_hit {np.mean([r["gt_hit"] for r in rr]):.3f} low-res {np.mean([r["lr_gt_hit"] for r in rr]):.3f} paired diff {100*e:+.1f} [{100*lo:+.1f},{100*hi:+.1f}] pts')
# (b) score strings read per 16-s chunk at 1152x640 vs 320x240, same model
def load(d):
    C={}
    for f in glob.glob(E+'/memory_splice/results/'+d+'/*.json'):
        try: x=json.load(open(f))
        except Exception: continue
        if x.get('captions'): C[x['video']]=(x['chunk_times'],x['captions'])
    return C
HR=load('lvb_cap_hr'); LR=load('lvb_cap')
SC=re.compile(r'\b(\d{1,3})\s*(?:-|to|:)\s*(\d{1,3})\b')
def scores(t):
    s=set()
    for a,b in SC.findall(t or ''):
        s.add((int(a),int(b)))
    return s
ovv=sorted(set(r['video'] for r in R.values() if r['strict']))
both=agree=anyh=anyl=n=0; chance=[]; pers=[]; pershi=0; perstot=0
for v in ovv:
    if v not in HR or v not in LR: continue
    th,ch=HR[v]; tl,cl=LR[v]
    lmap={tuple(t):c for t,c in zip(tl,cl)}
    hs=[scores(c) for c in ch]
    for k,(t,c) in enumerate(zip(th,ch)):
        if tuple(t) not in lmap: continue
        n+=1; h=hs[k]; l=scores(lmap[tuple(t)])
        anyh+=bool(h); anyl+=bool(l)
        if h and l:
            both+=1; agree+=bool(h&l)
            j=random.randrange(len(hs)); 
            if hs[j] and j!=k: chance.append(bool(hs[j]&l))
        if k+1<len(hs) and h and hs[k+1]:
            perstot+=1; pershi+=bool(h&hs[k+1])
P(f'(b) videos with a strict overlay question: {len(ovv)}; aligned 16-s chunks {n}; chunks with a score string: hi-res {anyh} ({100*anyh/n:.0f}%), low-res {anyl} ({100*anyl/n:.0f}%)')
P(f'    chunks where both give a score string {both}; share sharing one score {agree}/{both} ({100*agree/max(1,both):.0f}%); chance (low-res vs random other hi-res chunk, same video) {100*np.mean(chance):.0f}% (n={len(chance)})')
P(f'    persistence: consecutive hi-res chunks both with a score string {perstot}; share sharing a score {pershi}/{perstot} ({100*pershi/max(1,perstot):.0f}%)')
# (c) full-set paired MDE for store A (lvb_abl, cond store, M 8192, use): main vs other_store / no_store
L=collections.defaultdict(dict); kinds=collections.Counter()
for f in glob.glob(E+'/ovo_bench/results/lvb_abl/*.jsonl'):
    if not __import__('os').path.isfile(f): continue
    for l in open(f):
        x=json.loads(l)
        if x.get('kind')!='q': continue
        kinds[(x.get('cond'),x.get('reading'),x.get('score_kind'),x.get('M'))]+=1
        if x.get('cond')=='store' and x.get('M')==8192 and x.get('score_kind')=='use':
            L[x['id']][x['reading']]=(x['video'],x['correct'])
P('(c) lvb_abl kinds', dict(kinds))
for other in ['other_store','no_store']:
    pr=[(d['main'][0],d['main'][1]-d[other][1]) for d in L.values() if 'main' in d and other in d]
    if pr:
        e,lo,hi,nv=cboot(pr); hw=(hi-lo)/2
        P(f'    store A main - {other}: n={len(pr)} videos={nv} diff {100*e:+.1f} [{100*lo:+.1f},{100*hi:+.1f}] halfwidth {100*hw:.2f} -> MDE80 ~ {100*hw*2.8/1.96:.2f} pts')
# (d) manual audit tally (lead read all 15 strict-d2 and 17 broad-only-d2 questions; labels below)
lab={3982:'locate',4009:'derived',5256:'locate',4092:'read',3787:'maybe',4021:'locate',4765:'locate',3941:'read',4011:'locate',1896:'read',4007:'read',3939:'no',3935:'derived',5257:'read',3632:'maybe',
     916:'no',3539:'no',3630:'no',3928:'no',3930:'read',3931:'read',4010:'derived',4015:'derived',4026:'derived',4027:'derived',4086:'no',4145:'no',4151:'maybe',4178:'read',4307:'no',4325:'no',4337:'maybe'}
cnt=collections.Counter(lab.values()); P('(d) manual labels on 32 d2 candidates:', dict(cnt))
for g in [('read',),('read','derived'),('read','derived','maybe')]:
    ids=[i for i,v in lab.items() if v in g]
    vids=collections.Counter(Q[i]['video_rel'] for i in ids)
    e2=[R[i]['ev2'] for i in ids if R[i]['ev2'] is not None]
    P(f'    {"+".join(g)}: {len(ids)} questions, {len(vids)} videos {dict(vids)}; with 2fps448 evidence-only result {len(e2)}, already right there {sum(e2)}; hi-res caption gt_hit {sum(bool(R[i].get("gt_hit")) for i in ids)}, discriminative {sum(bool(R[i].get("disc")) for i in ids)}')

