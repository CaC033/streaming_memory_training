
import json,glob,os,collections,numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
nrm=lambda x: x/np.linalg.norm(x,axis=-1,keepdims=True)
QF=[x for x in json.load(open(B+'/data/vmt/qa_final.json')) if x.get('split')=='train' and x['fmt']=='mc' and len(x['options'])==4]
TX={}
def tx(stem):
    if stem not in TX:
        f=B+f'/results/r111/text/{stem}.npz'
        if not os.path.exists(f): TX[stem]=None
        else:
            z=np.load(f); TX[stem]=(dict((i,j) for j,i in enumerate(z['ids'])), np.concatenate([[0],np.cumsum(z['nopt'])]), z['tqo'].astype(np.float32))
    return TX[stem]
TI={}
def ti(stem):
    if stem not in TI:
        f=B+f'/results/r111/tiles/{stem}.npz'
        TI[stem]=None if not os.path.exists(f) else (np.load(f)['tiles'], nrm(np.load(f)['tile'].astype(np.float32)))
    return TI[stem]
items=[]
for x in QF:
    t=tx(x['stem']); g=ti(x['stem'])
    if t is None or g is None or x['id'] not in t[0]: continue
    ix,off,tqo=t; j=ix[x['id']]; O=nrm(tqo[off[j]:off[j+1]])
    T,W=g; a,b=x['ev']; h=np.where((T[:,0]<b)&(T[:,1]>a))[0]
    if len(h)==0: continue
    items.append(dict(id=x['id'],stem=x['stem'],type=x['type'],ans=O[x['gt']],ev=W[h],W=W,lng=int(np.argmax([len(o) for o in x['options']])==x['gt']),yes=x['options'][x['gt']].strip().lower().startswith('yes')))
print('usable train mc questions with text+tiles',len(items),'of',len(QF))
rng=np.random.default_rng(0)
byt=collections.defaultdict(list)
for it in items: byt[it['type']].append(it)
tot=collections.Counter()
for ty,L in sorted(byt.items(),key=lambda kv:-len(kv[1]))[:8]:
    st={}; 
    for s_ in L: st.setdefault(s_['stem'],[]).append(s_)
    stems=list(st)
    if len(stems)<4: continue
    npass=0;nunamb=0;N=2000;diag_row=0;diag_col=0
    for _ in range(N):
        ss=rng.choice(len(stems),4,replace=False); G=[st[stems[i]][rng.integers(len(st[stems[i]]))] for i in ss]
        A=np.stack([g['ans'] for g in G])                      # option j text (q_j + answer_j)
        S=np.array([[ (g['ev']@A[j]).max() for j in range(4)] for g in G])   # S[k,j]: video k evidence vs option j
        row=all(S[k,k]>np.delete(S[k],k).max() for k in range(4)); col=all(S[j,j]>np.delete(S[:,j],j).max() for j in range(4))
        diag_row+=row; diag_col+=col
        if row and col:
            npass+=1
            # whole-video ambiguity: a foreign option matching some other moment of video k at least as well as the true option matches k's evidence
            amb=any((G[k]['W']@A[j]).max()>=S[k,k] for k in range(4) for j in range(4) if j!=k)
            nunamb+=(not amb)
    print(f'{ty:40s} videos {len(stems):4d} q {len(L):5d} | card filter pass {npass/N:.3f} (row {diag_row/N:.3f}, col {diag_col/N:.3f}) | pass & no foreign option matches elsewhere in the video {nunamb/N:.3f}')
yn=[it for it in items if it['type'].startswith('object/object-existence')]
print('object-existence usable',len(yn),'answer yes',sum(it['yes'] for it in yn))
print('longest-correct share among usable',np.mean([it['lng'] for it in items]).round(3))

