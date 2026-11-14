
import json, re, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=B+'/analysis_ovo111/ideation19/checker2'
nrm=lambda x: x/np.linalg.norm(x,axis=-1,keepdims=True)
z=np.load(OD+'/f6_words.npz'); Wd=list(z['words']); nfit=int(z['nfit']); WE=z['WE'].astype(np.float64); QE=z['QE'].astype(np.float64)
STOP=set("""a an the of to in on at for with by from and or but is are was were be been being this that these those it its his her their them they he she we you i
 as into onto over under than then there here what which who whom whose when where why how not no yes do does did done has have had having can could would should will may might must
 very more most some any each both all one two three four five six seven eight nine ten first second third other another such only also just about after before while during
 up down out off again further once same own so too s t don now video shown shows show seen appears appear person people man woman someone something""".split())
def words(s): return [w for w in re.findall(r"[a-z][a-z'-]+", s.lower()) if len(w)>=3 and w not in STOP]
mw=WE[:nfit].mean(0); mq=QE[:nfit].mean(0)
X=nrm(WE-mw); Y=nrm(QE-mq)
rng=np.random.default_rng(0); perm=rng.permutation(nfit); tr=perm[:int(.9*nfit)]; ho=perm[int(.9*nfit):]
def proc(Xa,Ya): U,_,Vt=np.linalg.svd(Xa.T@Ya); return U@Vt
def ridge(Xa,Ya,al=1.0): return np.linalg.solve(Xa.T@Xa+al*np.eye(Xa.shape[1]),Xa.T@Ya)
for nm,fn in (('procrustes',proc),('ridge a=1',ridge),('ridge a=10',lambda a,b: ridge(a,b,10.0))):
    M=fn(X[tr],Y[tr]); P=nrm(X[ho]@M); S=P@Y[ho].T; r=(-S).argsort(1)
    top1=np.mean(r[:,0]==np.arange(len(ho))); top10=np.mean([i in r[i,:10] for i in range(len(ho))])
    print(f'held-out word retrieval ({len(ho)} words, chance {1/len(ho):.4f}): {nm}: top1 {top1:.3f} top10 {top10:.3f}')
# same check inside WeMM space and inside Qwen space for reference: neighbours preserved?
Wp=proc(X[:nfit],Y[:nfit]); Wr=ridge(X[:nfit],Y[:nfit],10.0)
# ---- LVBench evidence segments ----
LQ={x['id']:x for x in map(json.loads,open(B+'/data/lvb_full_stream.jsonl'))}; VALL=json.load(open(B+'/data/qsel51.json'))['videos']; TL=B+'/results/r101/r83v/v'
widx={w:i for i,w in enumerate(Wd)}
allt=np.concatenate([np.load(f'{TL}/{v}.npz')['tile'].astype(np.float64) for v in VALL]); gmean=allt.mean(0)
print('modality gap: cos(mean video tile, mean word text vector) = %.3f ; |mean video|/|mean text| = %.3f'%(float(nrm(gmean)@nrm(mw)),np.linalg.norm(gmean)/np.linalg.norm(mw)))
res={k:[0,0,0] for k in ('wemm_sentence','wemm_words','qwen_proc','qwen_ridge','wemm_words_globalmean','qwen_proc_globalmean')}
oth={k:0 for k in res}; n=0; nwq=0; nb_hit=[0,0,0]; nsolv=0
for v in VALL:
    zz=np.load(f'{TL}/{v}.npz'); T=zz['tiles']; Wv=zz['tile'].astype(np.float64); u=VALL[(VALL.index(v)+1)%len(VALL)]; Wu=np.load(f'{TL}/{u}.npz')['tile'].astype(np.float64)
    mv=Wv.mean(0); mu_=Wu.mean(0); qix={int(q):i for i,q in enumerate(zz['qids'])}
    for qid,i in qix.items():
        x=LQ[qid]; gt=x['gt']; a,b=x['ev_a'],x['ev_b']
        h=np.where((T[:,0]<=b)&(T[:,1]>a))[0]
        if len(h)==0: h=np.array([int(np.argmin(np.abs(T.mean(1)-(a+b)/2)))])
        ow=[[widx[w] for w in words(o) if w in widx] for o in x['options']]
        if any(len(o)==0 for o in ow): continue
        n+=1
        O=nrm(zz['tqo'][i].astype(np.float64)); hx=h%len(Wu)
        def best(seg_fn, space):
            sc=[]
            for o in ow:
                s=[]
                for t in h if seg_fn=='own' else hx:
                    base=(Wv[t]-mv) if seg_fn=='own' else (Wu[t]-mu_)
                    if space.endswith('globalmean'): base=(Wv[t] if seg_fn=='own' else Wu[t])-gmean
                    vq=nrm(base)
                    if space.startswith('wemm_words'): s.append(np.mean(X[o]@vq))
                    elif space.startswith('qwen_proc'): s.append(np.mean(Y[o]@nrm(vq@Wp)))
                    elif space=='qwen_ridge': s.append(np.mean(Y[o]@nrm(vq@Wr)))
                sc.append(max(s))
            return int(np.argmax(sc)==gt)
        sent_own=int(np.argmax((nrm(Wv[h])@O.T).max(0))==gt); sent_oth=int(np.argmax((nrm(Wu[hx])@O.T).max(0))==gt)
        res['wemm_sentence'][0]+=sent_own; oth['wemm_sentence']+=sent_oth
        for k in ('wemm_words','qwen_proc','qwen_ridge','wemm_words_globalmean','qwen_proc_globalmean'):
            res[k][0]+=best('own',k); oth[k]+=best('oth',k)
        if sent_own:
            nsolv+=1
            # nearest 50 words (of the 4022-word list) to the mapped evidence segment: does a correct-option word appear? a wrong-option word?
            vq=nrm(Wv[h[0]]-mv); yq=nrm(vq@Wp); nb=set((-(Y@yq)).argsort()[:50].tolist())
            vx=nrm(Wu[hx[0]]-mu_); yx=nrm(vx@Wp); nbx=set((-(Y@yx)).argsort()[:50].tolist())
            nb_hit[0]+=int(len(nb&set(ow[gt]))>0); nb_hit[1]+=int(any(len(nb&set(ow[j]))>0 for j in range(len(ow)) if j!=gt)); nb_hit[2]+=int(len(nbx&set(ow[gt]))>0)
print(f'LVB questions with >=1 listed content word in every option: {n}')
for k in res: print(f'  option ranked first by {k:22s}: own evidence tile {res[k][0]:3d} ({res[k][0]/n:.3f}) | other video same slot {oth[k]:3d} ({oth[k]/n:.3f}) | own-other {res[k][0]-oth[k]:+d}')
print(f'nearest-50 words of the Procrustes-mapped evidence tile, on the {nsolv} questions WeMM sentence-level solves: contains a correct-option word {nb_hit[0]}, contains a wrong-option word {nb_hit[1]}; other-video tile contains the correct-option word {nb_hit[2]}')

