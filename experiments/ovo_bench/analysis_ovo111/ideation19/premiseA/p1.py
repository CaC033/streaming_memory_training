
import pickle, numpy as np, re, sys
OD='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/premiseA'
D=pickle.load(open(OD+'/data.pkl','rb')); VAL,LV=D['VAL'],D['LV']
nrm=lambda x: x/np.linalg.norm(x,axis=-1,keepdims=True)
rng=np.random.default_rng(0); NB=2000
def P(*a): print(*a, flush=True)
def zc(x): x=np.asarray(x,float); return x-x.mean()
def by_prop(Wp,nT): return Wp[np.minimum(np.floor(np.arange(nT)*len(Wp)/nT).astype(int),len(Wp)-1)]
def lvgroups(v,W=None):
    W=LV['W'][v] if W is None else W; return nrm(np.stack([W[a:b+1].mean(0) for a,b in zip(LV['gf'][v],LV['gl'][v])]))
YES=re.compile(r'^\s*(yes|yeah|是|有)\b',re.I); NO=re.compile(r'^\s*(no|not|没有|否)\b',re.I)
def fmt_feats(opts):
    n=len(opts); L=np.array([len(o) for o in opts],float); rk=np.argsort(np.argsort(-L,kind='stable'),kind='stable')
    F=np.zeros((n,10)); F[np.arange(n),np.arange(n)]=1  # letter one-hot (<=5)
    F[:,5]=(rk==0); F[:,6]=rk/(n-1); F[:,7]=np.log(L); F[:,8]=[bool(YES.match(o)) for o in opts]; F[:,9]=[bool(NO.match(o)) for o in opts]
    return F-F.mean(0)
# ---------- build per-question records ----------
def val_recs(bud='2048',pre=''):
    R=[]
    for q in VAL['Q']:
        t=q['stream']; Wo=nrm(VAL['W'][t]); Wx=nrm(by_prop(VAL['W'][VAL['partner'][t]],len(Wo))); O=nrm(q['O']); ev=q['ev']
        Co=Wo@O.T; Cx=Wx@O.T; lg={k:np.array(q['lg'][f'{pre}{k}_{bud}'],float) for k in ('none','own','other','mean','bdo','bdd')}
        R.append(dict(cl=q['stem'],gt=q['gt'],opts=q['options'],lg=lg,Co=Co,Cx=Cx,ev=ev,b=q['b34'],q=q))
    return R
def lv_recs():
    R=[]; G={v:lvgroups(v) for v in LV['W']}
    Gx={}
    for v in LV['W']:
        u=LV['other'][v]; nT=len(LV['W'][v]); Wx=LV['W'][u][np.arange(nT)%len(LV['W'][u])]; Gx[v]=lvgroups(v,Wx)
    for q in LV['Q']:
        v=q['video']; O=nrm(q['O']); lg={'none':np.array(q['lg']['carved_none'],float),'own':np.array(q['lg']['own'],float),'other':np.array(q['lg']['other'],float)}
        hard=0
        R.append(dict(cl=v,gt=q['gt'],opts=q['options'],lg=lg,Co=G[v]@O.T,Cx=Gx[v]@O.T,ev=list(q['hit']),q=q))
    return R
def acc(R,key): return sum(int(np.argmax(r['lg'][key])==r['gt']) for r in R)
# ---------- task 1 regression ----------
def design(R,target):
    X={'F':[],'P':[],'C':[]}; y=[]; cl=[]
    for r in R:
        F=fmt_feats(r['opts']); n=len(r['opts'])
        dn=zc(r['lg']['own']-r['lg']['none']); dx=zc(r['lg']['other']-r['lg']['none'])
        evo=r['Co'][r['ev']].max(0); allo=r['Co'].max(0); evx=r['Cx'][r['ev']].max(0); allx=r['Cx'].max(0)
        if target=='own': yy=dn; C=np.stack([zc(evo),zc(allo)],1)
        else: yy=dn-dx; C=np.stack([zc(evo),zc(allo),zc(evx),zc(allx)],1)
        X['F'].append(F); X['P'].append(zc(r['lg']['none'])[:,None]); X['C'].append(C); y.append(yy); cl+= [r['cl']]*n
    return {k:np.concatenate(v) for k,v in X.items()}, np.concatenate(y), np.array(cl)
def oof_sse(X,y,cl):
    ucl=np.unique(cl); sse={}
    for c in ucl:
        te=cl==c; tr=~te
        if X.shape[1]==0: p=np.zeros(te.sum())
        else:
            b=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0]; p=X[te]@b
        sse[c]=float(((y[te]-p)**2).sum())
    return sse
def task1(R,name):
    for target in ('own','own_minus_other'):
        X,y,cl=design(R,target); ucl=np.unique(cl); sst={c:float((y[cl==c]**2).sum()) for c in ucl}
        mods={'F':['F'],'P':['P'],'C':['C'],'F+P':['F','P'],'F+C':['F','C'],'F+P+C':['F','P','C']}
        S={m:oof_sse(np.concatenate([X[k] for k in ks],1),y,cl) for m,ks in mods.items()}
        idx=rng.integers(0,len(ucl),(NB,len(ucl)))
        def arr(d): return np.array([d[c] for c in ucl])
        T=arr(sst); A={m:arr(S[m]) for m in S}
        def r2(m,ix=None): ix=np.arange(len(ucl)) if ix is None else ix; return 1-A[m][ix].sum()/T[ix].sum()
        def pr2(full,red,ix=None): ix=np.arange(len(ucl)) if ix is None else ix; return (A[red][ix].sum()-A[full][ix].sum())/A[red][ix].sum()
        out=[]
        for lab,f in [('R2 F',lambda ix: r2('F',ix)),('R2 P',lambda ix: r2('P',ix)),('R2 C',lambda ix: r2('C',ix)),('R2 F+P',lambda ix: r2('F+P',ix)),('R2 F+P+C',lambda ix: r2('F+P+C',ix)),
                      ('偏R2 C|F',lambda ix: pr2('F+C','F',ix)),('偏R2 C|F+P',lambda ix: pr2('F+P+C','F+P',ix)),('偏R2 F|C',lambda ix: pr2('F+C','C',ix)),('偏R2 P|F',lambda ix: pr2('F+P','F',ix))]:
            pt=f(None); bs=np.array([f(ix) for ix in idx]); out.append(f'{lab} {pt:+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]')
        P(f'| {name} | {target} | 题 {len(R)} 视频 {len(ucl)} | '+' ; '.join(out)+' |')
# ---------- task 2 differential scoring ----------
LAM=np.round(np.arange(0,5.01,0.1),2)
def correct_mat(R,a,b):  # for each lambda, correct vector of none + lam*(a-b)
    M=np.zeros((len(LAM),len(R)),int)
    for j,r in enumerate(R):
        n0=r['lg']['none']; d=zc(r['lg'][a]-r['lg'][b]) if b else zc(r['lg'][a])
        M[:,j]=np.argmax(n0[None,:]+LAM[:,None]*d[None,:],1)==r['gt']
    return M
def split_eval(R,M,seed):
    cl=np.array([r['cl'] for r in R]); ucl=np.unique(cl); g=np.random.default_rng(seed).permutation(ucl); h=set(g[:len(g)//2])
    m=np.array([c in h for c in cl]); pred=np.zeros(len(R),int); lams=[]
    for tr,te in ((m,~m),(~m,m)):
        s=M[:,tr].sum(1); li=int(np.argmax(s)); lams.append(LAM[li]); pred[te]=M[li,te]
    return pred,lams
def cboot(v,cl):
    ucl=np.unique(cl); s=np.array([v[cl==c].sum() for c in ucl]); idx=rng.integers(0,len(ucl),(NB,len(ucl))); b=s[idx].sum(1); return v.sum(),np.percentile(b,2.5),np.percentile(b,97.5)
def task2(R,name,variants):
    cl=np.array([r['cl'] for r in R]); base=np.array([int(np.argmax(r['lg']['none'])==r['gt']) for r in R])
    P(f'\n#### {name}：不读 {base.sum()}/{len(R)}；'+'，'.join(f'读{k} {acc(R,k)}' for k in R[0]['lg'] if k!='none'))
    P('| 打分 | 答对（种子0 两半交换） | 选出的 λ | 200 次随机分半的平均答对 [2.5%,97.5%] | 比不读多（种子0，按视频自助 95%） |')
    preds={}
    for lab,(a,b) in variants.items():
        M=correct_mat(R,a,b); pred,lams=split_eval(R,M,0); preds[lab]=pred
        tot=[split_eval(R,M,s)[0].sum() for s in range(200)]
        d,lo,hi=cboot(pred-base,cl)
        P(f'| {lab} | {pred.sum()} | {lams} | {np.mean(tot):.1f} [{np.percentile(tot,2.5):.0f},{np.percentile(tot,97.5):.0f}] | {d:+d} [{lo:+.0f},{hi:+.0f}] |')
    return preds,cl
def pair(preds,cl,a,b,lbl):
    d,lo,hi=cboot(preds[a]-preds[b],cl); P(f'- {lbl}：{a} − {b} = {d:+d} [{lo:+.0f},{hi:+.0f}]；只有前者对 {int(((preds[a]==1)&(preds[b]==0)).sum())}，只有后者对 {int(((preds[a]==0)&(preds[b]==1)).sum())}')
if __name__=='__main__':
    part=sys.argv[1]
    if part=='t1':
        P('| 数据 | 目标 | 规模 | 留一视频交叉验证 R²（OOF）与偏 R² [按视频自助 95%] |'); P('|---|---|---|---|')
        task1(val_recs('2048',''),'验证 2K 保留'); task1(val_recs('2048','del_'),'验证 2K 删证据'); task1(lv_recs(),'LVBench')
    if part=='t2':
        for nm,R in (('验证 2K 保留（ovo-112 同作业）',val_recs('2048','')),('验证 2K 删证据',val_recs('2048','del_')),('验证 8K 保留',val_recs('8192',''))):
            V={'F2 本视频−平均段':('own','mean'),'F2 本视频−别的视频':('own','other'),'对照 别的视频−平均段':('other','mean'),'对照 别的视频2−别的视频（bdo−other）':('bdo','other'),
               '参照 只放大本视频读':('own','none'),'参照 只放大别的视频读':('other','none')}
            pr,cl=task2(R,nm,V)
            pair(pr,cl,'F2 本视频−平均段','对照 别的视频−平均段','本视频版 vs 对照（参照=平均段）')
            pair(pr,cl,'F2 本视频−别的视频','对照 别的视频2−别的视频（bdo−other）','本视频版 vs 对照（参照=别的视频）')
            pair(pr,cl,'F2 本视频−平均段','参照 只放大本视频读','差分 vs 只放大')
        R=lv_recs()
        # letter-shift control: mean (own-other) per letter over other videos
        for r in R:
            oth=[zc(x['lg']['own']-x['lg']['other']) for x in R if x['cl']!=r['cl']]; r['lg']['letter']=np.mean(oth,0)
        V={'F2 本视频−别的视频':('own','other'),'对照 固定字母偏移（留一视频平均的 本视频−别的视频）':('letter',None),'参照 只放大本视频读':('own','none'),'参照 只放大别的视频读':('other','none')}
        pr,cl=task2(R,'LVBench 314（不读 = carved_none）',V)
        pair(pr,cl,'F2 本视频−别的视频','对照 固定字母偏移（留一视频平均的 本视频−别的视频）','本视频版 vs 字母偏移对照')
        pair(pr,cl,'F2 本视频−别的视频','参照 只放大本视频读','差分 vs 只放大')

