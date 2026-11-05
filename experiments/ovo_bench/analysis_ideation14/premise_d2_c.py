# premise_d2_c.py — (1) store A composition vs time share on the 5 r29 KV-dump videos (random-retention premise);
# (2) option defects (duplicate options) among counting/ordinal questions and all LVBench.
# Rules fixed before outputs: per-second r31 embedding, L2 norm, PCA-64 (2000 random s), k-means k=32 seed 0; store entries = kind value
# most frequent among non-recent entries (printed); share by entry count; ratio = store share / time share (seconds before question).
import json,glob,os,collections,numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'; H=os.path.dirname(os.path.abspath(__file__))
rng=np.random.default_rng(13)
def km(X,k,it=25,seed=0):
    r=np.random.default_rng(seed); C=X[r.choice(len(X),k,replace=False)]
    for _ in range(it):
        a=np.argmax(X@C.T,1)
        for j in range(k):
            m=a==j
            if m.any(): c=X[m].mean(0); C[j]=c/(np.linalg.norm(c)+1e-9)
    return np.argmax(X@C.T,1)
allr=[]
for f in sorted(glob.glob(E+'/ovo_bench/results/r29/att/*.npz')):
    v=os.path.basename(f)[:-4]; z=np.load(f)
    kind=z['kind']; chk=z['chk']; print(v,'kind values',dict(collections.Counter(kind.tolist())),'chk range',chk.min(),chk.max())
    X=np.load(E+'/ovo_bench/results/r31/feat/%s.npz'%v)['mean'].astype(np.float32); X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-9
    mu=X.mean(0); S=X[rng.choice(len(X),min(2000,len(X)),replace=False)]-mu; _,_,Vt=np.linalg.svd(S,full_matrices=False)
    Z=(X-mu)@Vt[:64].T; Z/=np.linalg.norm(Z,axis=1,keepdims=True)+1e-9; lab=km(Z,32)
    T=min(len(lab),int(chk.max())+1)
    for kv in sorted(set(kind.tolist())):
        sel=(kind==kv)&(chk>=0)&(chk<T)
        if sel.sum()<200: continue
        ts=np.bincount(lab[:T],minlength=32)/T; ss=np.bincount(lab[chk[sel]],minlength=32)/sel.sum()
        ok=ts>0; ratio=ss[ok]/ts[ok]
        o=np.argsort(-ts); top3=o[:3]
        from_rank=np.corrcoef(np.argsort(np.argsort(ts[ok])),np.argsort(np.argsort(ratio)))[0,1]
        print('  kind %d entries %d | time share of 3 largest clusters %s -> store share %s | Spearman(time share, store/time ratio) %+.2f | ratio range %.2f-%.2f'%(
            kv,sel.sum(),np.round(ts[top3],3).tolist(),np.round(ss[top3],3).tolist(),from_rank,ratio.min(),ratio.max()))
        allr.append((v,kv,from_rank,float(ss[top3].sum()/ts[top3].sum())))
print('summary (video, kind, spearman, store/time share of 3 largest clusters):',allr)
Q=[json.loads(l) for l in open(E+'/ovo_bench/data/lvb_full_stream.jsonl')]
K=json.load(open(H+'/kind.json'))
dup=[q for q in Q if len(set(o.strip().lower() for o in q['options']))<len(q['options'])]
print('\nLVBench questions with duplicate option text: %d / %d'%(len(dup),len(Q)))
for q in dup:
    if str(q['id']) in K: print('  id',q['id'],K[str(q['id'])],'options',q['options'],'gt',q['gt_letter'],'|',q['question'][:120])

