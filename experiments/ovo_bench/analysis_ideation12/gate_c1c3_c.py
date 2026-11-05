
import json, glob, collections, numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
rng=np.random.default_rng(2)
rows={r['id']:r for r in json.load(open(E+'/ovo_bench/analysis_ideation12/err_rows.json'))}
Q={}
for l in open(E+'/ovo_bench/data/lvb_full_stream.jsonl'):
    d=json.loads(l); Q[d['id']]=d
F={}
for f in sorted(glob.glob(E+'/memory_splice/results/lvb_fact/p*.jsonl')):
    for l in open(f):
        x=json.loads(l)
        if x.get('kind') not in (None,'q'): continue
        gt='ABCDEFGH'.index(x['answer'])
        F[int(x['uid'])]={k.split(' ')[0]:int(np.argmax(v)==gt) for k,v in x['res'].items()}
pre=lambda i: Q[i]['ev_a']/60; post=lambda i:(Q[i]['realtime']-Q[i]['ev_b'])/60
ov=[i for i in F if i in rows and rows[i]['F'] is not None]
print('comparability: on the 974, full-cache acc (ovo-03) =%.3f, ms-42 cell1 =%.3f; P(cell1 right|full right)=%.3f P(cell1 right|full wrong)=%.3f'%(
 np.mean([rows[i]['F'] for i in ov]), np.mean([F[i]['1'] for i in ov]), np.mean([F[i]['1'] for i in ov if rows[i]['F']==1]), np.mean([F[i]['1'] for i in ov if rows[i]['F']==0])))
# ms-42 analogue of interference rate: among cell-3-right questions, P(cell1 wrong) (stream-encoded) and P(cellA wrong) (clean-encoded)
def bootv(ii,fn,B=2000):
    vids=collections.defaultdict(list)
    for i in ii: vids[rows[i]['video']].append(i)
    V=list(vids); bs=[fn([j for k in rng.choice(len(V),len(V)) for j in vids[V[k]]]) for _ in range(B)]
    return fn(ii),*np.percentile(bs,[2.5,97.5])
print('\nms-42 context (window + oracle evidence KV), among cell-3-right questions:')
P3=[i for i in F if F[i]['3']==1 and i in rows]
for lab,s in [('pre<3',[i for i in P3 if pre(i)<3]),('pre>=3',[i for i in P3 if pre(i)>=3])]:
    w1=np.mean([1-F[i]['1'] for i in s]); wA=np.mean([1-F[i]['A'] for i in s]); wC=np.mean([1-F[i]['C'] for i in s])
    fw=np.mean([1-rows[i]['F'] for i in s])
    print(f'  {lab:7s} n={len(s):3d} full-cache wrong={fw:.3f} | cell1 wrong={w1:.3f} cellA wrong={wA:.3f} cellC wrong={wC:.3f}')
lo=[i for i in P3 if pre(i)<3]; hi=[i for i in P3 if pre(i)>=3]
for lab,c in [('full cache','F'),('cell1 stream-encoded','1'),('cellA clean-encoded','A')]:
    g=(lambda i:1-rows[i]['F']) if c=='F' else (lambda i,c=c:1-F[i][c])
    allii=lo+hi
    fn=lambda ii: np.mean([g(i) for i in ii if pre(i)>=3])-np.mean([g(i) for i in ii if pre(i)<3]) if any(pre(i)<3 for i in ii) and any(pre(i)>=3 for i in ii) else np.nan
    t=bootv(allii,fn)
    print(f'  step (pre>=3 minus pre<3) in wrong rate, {lab:22s} {t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]')
# ---------- M5 within-video saturation among pre>=3 in full set (EV==1)
P=[r for r in rows.values() if r['EV']==1 and r['F'] is not None and Q[r['id']]['ev_a']>=180]
y=np.array([1-r['F'] for r in P],float); x=np.log(np.array([Q[r['id']]['ev_a']/60 for r in P])); sp=np.log1p(np.array([r['span'] for r in P],float)/60)
vid=np.array([r['video'] for r in P]); Vs=np.unique(vid); ix={v:np.where(vid==v)[0] for v in Vs}
def dm(a):
    a=a.astype(float).copy()
    for v in Vs: a[ix[v]]-=a[ix[v]].mean()
    return a
X=np.column_stack([dm(x),dm(sp)]); yd=dm(y)
b=np.linalg.lstsq(X,yd,rcond=None)[0]
bs=[np.linalg.lstsq(X[ii],yd[ii],rcond=None)[0][0] for ii in (np.concatenate([ix[v] for v in rng.choice(Vs,len(Vs))]) for _ in range(1000))]
print(f'\nM5 within-video LPM, pre>=3 min (n={len(P)}): log pre {b[0]:+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] per unit log (x2.7 more pre)')
# ---------- early questions: are they a different population?
Pq=[r for r in rows.values() if r['EV'] is not None]
for lo_,hi_ in [(0,3),(3,1e9)]:
    s=[r for r in Pq if lo_<=Q[r['id']]['ev_a']/60<hi_]
    print(f'  pre {lo_}-{hi_ if hi_<1e8 else "inf"} min n={len(s)} EV acc={np.mean([r["EV"] for r in s]):.3f} QO acc={np.mean([r["QO"] for r in s]):.3f} full acc={np.mean([r["F"] for r in s if r["F"] is not None]):.3f} opening-word share={np.mean([any(w in Q[r["id"]]["question"].lower() for w in ["opening","beginning","start","first"]) for r in s]):.2f}')
# ---------- subsets for the planned test
def bucket(r):
    if r['A']==1: return 'A'
    if r['stable']==0: return 'noise'
    if r['F']==1: return 'lost'
    if r['EV'] is None: return '?'
    return 'D1' if r['EV']==1 else 'D2'
D1=[r for r in rows.values() if bucket(r)=='D1']
S113=[r for r in D1 if Q[r['id']]['ev_a']>=180]; S90=[r for r in S113 if r['nb'] and r['nb']>0]
print('\nsubsets: D1',len(D1),'| pre>=3',len(S113),'videos',len({r['video'] for r in S113}),'| +store holds answer entry',len(S90),'videos',len({r['video'] for r in S90}))
# realistic oracle effect on the 113 from ms-42 A-1 (questions present in lvb_fact)
o=[r['id'] for r in S113 if r['id'] in F]; o90=[r['id'] for r in S90 if r['id'] in F]
for lab,ii in [('113',o),('90',o90)]:
    t=bootv(ii,lambda jj: np.mean([F[j]['A']-F[j]['1'] for j in jj]))
    t2=bootv(ii,lambda jj: np.mean([F[j]['3']-F[j]['1'] for j in jj]))
    print(f'  ms-42 on subset {lab} (n={len(ii)} in lvb_fact): clean-encoding A-1 {t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}] | total 3-1 {t2[0]:+.3f} [{t2[1]:+.3f},{t2[2]:+.3f}] | cell1 acc {np.mean([F[j]["1"] for j in ii]):.3f}')
    t3=bootv(ii,lambda jj: np.mean([F[j]['A']*(1-F[j]['1']) for j in jj])); t4=bootv(ii,lambda jj: np.mean([F[j]['1']*(1-F[j]['A']) for j in jj]))
    print(f'     discordant: A right&1 wrong {t3[0]:.3f}, 1 right&A wrong {t4[0]:.3f}')
# ---------- power by simulation with real video assignment, video bootstrap CI
def power(sub, delta, p0=0.07, harm=0.10, icc=0.1, nsim=300, B=400):
    vids=collections.defaultdict(list)
    for k,r in enumerate(sub): vids[r['video']].append(k)
    V=list(vids); n=len(sub); hits=0; los=[]
    for _ in range(nsim):
        base=(rng.random(n)<p0).astype(int)
        # video-level heterogeneity of gain probability among baseline-wrong items
        g=np.zeros(n)
        if icc>0 and 0<delta<1:
            a=delta*(1-icc)/icc; bb=(1-delta)*(1-icc)/icc
            for v in V: g[vids[v]]=rng.beta(a,bb)
        else: g[:]=delta
        tr=np.where(base==1,(rng.random(n)>harm).astype(int),(rng.random(n)<g).astype(int))
        d=tr-base; bs=[]
        for _ in range(B):
            s=rng.choice(len(V),len(V)); ii=[j for k in s for j in vids[V[k]]]; bs.append(d[ii].mean())
        lo=np.percentile(bs,2.5); hits+=lo>0
    return hits/nsim
print('\npower (95% video-bootstrap lower bound > 0), baseline rerun acc 0.07, harm 10% of baseline-right, gain-prob ICC 0.1:')
for lab,sub in [('113',S113),('90',S90)]:
    res=[]
    for dl in [0.06,0.09,0.12,0.15,0.18,0.22]:
        res.append((dl,power(sub,dl)))
    print('  ',lab,' '.join(f'gain {d:.2f}->power {p:.2f}' for d,p in res))

