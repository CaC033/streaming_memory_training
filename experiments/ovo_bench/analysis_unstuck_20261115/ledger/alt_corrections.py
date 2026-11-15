
import json, glob, numpy as np, sys, itertools
sys.argv=['x']; 
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; RS=B+'/results/'
def load(pat):
    rows=[]
    for f in sorted(glob.glob(RS+pat)):
        for l in open(f):
            r=json.loads(l)
            if r.get('kind')=='q': rows.append(r)
    rows.sort(key=lambda r:(r['video'],r['id'])); return rows
def setup(rows):
    vids=sorted({r['video'] for r in rows}); cl=np.array([vids.index(r['video']) for r in rows]); gt=np.array([r['gt'] for r in rows]); return len(vids),cl,gt
def avgS(rows,b):
    S=np.zeros((len(rows),4))
    for k in range(4):
        X=np.array([r['lg'][f'{b}@o{k}'] for r in rows],float); S+=X[:,[(j-k)%4 for j in range(4)]]
    return S
def lovo_mean(Xc,cl,nv):
    S=np.zeros((nv,4)); np.add.at(S,cl,Xc); n=np.bincount(cl,minlength=nv).astype(float); return (S.sum(0)[None]-S)/(n.sum()-n)[:,None]
def m1(X,cl,nv): Xc=X-X.mean(1,keepdims=True); return (Xc-lovo_mean(Xc,cl,nv)[cl]).argmax(1)
def m3(X,cl,nv):
    Xc=X-X.mean(1,keepdims=True); Z=Xc/(Xc.std(1,keepdims=True)+1e-6); return (Z-lovo_mean(Z,cl,nv)[cl]).argmax(1)
def prior_match(Xc,iters=200,lr=0.5):
    b=np.zeros(4)
    for _ in range(iters):
        p=np.bincount((Xc-b).argmax(1),minlength=4)/len(Xc); b+=lr*(p-0.25)*Xc.std(); lr*=0.985
    return b
def m5(X,cl,nv):
    Xc=X-X.mean(1,keepdims=True); out=np.zeros(len(X),int)
    for v in range(nv):
        b=prior_match(Xc[cl!=v]); out[cl==v]=(Xc[cl==v]-b).argmax(1)
    return out
def oracle_const(X,target):  # best constant offset to reproduce avg decisions (in-sample, coordinate search)
    Xc=X-X.mean(1,keepdims=True); b=Xc.mean(0).copy(); best=(( (Xc-b).argmax(1)==target).sum())
    for it in range(3):
        for p in range(4):
            for d in np.linspace(-3,3,61):
                bb=b.copy(); bb[p]=Xc.mean(0)[p]+d; s=((Xc-bb).argmax(1)==target).sum()
                if s>best: best=s;b=bb
    return b,best
SETS=[('r123/lvb/*.jsonl',['r0','W1:own','W1:other','W2:own','W2:other','masked_none','masked_W1:own','masked_W2:own']),
      ('r118/eval/L_final_lvb.jsonl',['none','own','other']),('r119/eval/G_lvb.jsonl',['none','own','other','ev']),('r117/P1_lvb_part0.jsonl',['P1:own','P1:other']),('r121/eval/Dft_lvb_part*.jsonl',['own','other','a','b'])]
tot={k:[] for k in ('raw','m1','m3','m5','m6')}
for pat,conds in SETS:
    rows=load(pat); nv,cl,gt=setup(rows)
    for c in conds:
        X=np.array([r['lg'][c+'@o0'] for r in rows],float); S=avgS(rows,c); av=S.argmax(1)
        d={'raw':X.argmax(1),'m1':m1(X,cl,nv),'m3':m3(X,cl,nv),'m5':m5(X,cl,nv)}
        line=f'{pat[:22]:22s} {c:14s} avg {int((av==gt).sum()):3d} |'
        for k,v in d.items():
            line+=f' {k} {int((v==gt).sum()):3d} (same {int((v==av).sum()):3d})'; tot[k].append(int((v==gt).sum())-int((av==gt).sum()))
        b,best=oracle_const(X,av); o=((X-X.mean(1,keepdims=True)-b).argmax(1))
        line+=f' | oracle-const {int((o==gt).sum())} (same {best})'
        print(line)
for k,v in tot.items():
    if v: print(k,'mean err %.1f mae %.1f'%(np.mean(v),np.mean(np.abs(v))))
# heterogeneity of the per-question position effect for r0
rows=load('r123/lvb/*.jsonl'); nv,cl,gt=setup(rows)
for c in ('r0','W2:own','masked_none'):
    P=np.zeros((len(rows),4)); 
    for k in range(4):
        X=np.array([r['lg'][f'{c}@o{k}'] for r in rows],float); P+=X-X.mean(1,keepdims=True)
    P/=4  # per-question mean centred score at each POSITION over the 4 orders = position effect free of content
    S=avgS(rows,c)/4; Sc=S-S.mean(1,keepdims=True)  # content effect per original option
    print(c,'position effect mean',np.round(P.mean(0),2),'sd across questions',np.round(P.std(0),2),'| content effect sd (per option)',np.round(Sc.std(),2),
          '| share of questions where the top position effect exceeds the content margin (top1-top2 of order-avg):',round(float(np.mean((P.max(1)-np.sort(P,1)[:,-2])>(np.sort(Sc,1)[:,-1]-np.sort(Sc,1)[:,-2]))),3))
    # agreement between the 4 single orders
    acc=[int((np.array([r['lg'][f'{c}@o{k}'] for r in rows]).argmax(1)==(gt-k)%4).sum()) for k in range(4)]
    print('   right in each single order o0..o3:',acc,' order-avg:',int((S.argmax(1)==gt).sum()))

