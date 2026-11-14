
import pickle, numpy as np, glob, json, sys
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=B+'/analysis_ovo111/ideation19/premiseA'
D=pickle.load(open(OD+'/data.pkl','rb')); VAL,LV=D['VAL'],D['LV']
def P(*a): print(*a, flush=True)
nrm=lambda x: x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def by_prop(Wp,nT): return Wp[np.minimum(np.floor(np.arange(nT)*len(Wp)/nT).astype(int),len(Wp)-1)]
# global prior from training tiles not used in val/LVBench streams
VS=json.load(open(f'{B}/data/vmt/streams_val2.json')); used=set(pc['stem'] for s in VS for pc in s['pieces'])
fs=[f for f in sorted(glob.glob(f'{B}/results/r111/tiles/*.npz')) if f.split('/')[-1][:-4] not in used][:300]
G=np.concatenate([np.load(f)['tile'].astype(np.float32) for f in fs]); gm=G.mean(0); gv=G.var(0)
P(f'- 先验均值/方差：{len(fs)} 个不在验证流里的训练视频，{len(G)} 段')
def t_raw(W,O=None): return W, O
def t_b1(W,O=None):   # causal: mean of earlier segments of this stream (prior weight 1 = global mean)
    cs=np.cumsum(np.vstack([np.zeros((1,W.shape[1])),W[:-1]]),0); n=np.arange(len(W))[:,None]; mu=(cs+gm)/(n+1); return W-mu, O
def t_b2(W,O=None): return W-W.mean(0), O
def t_c1(W,O=None):   # causal diagonal whitening with prior weight 5
    k=5; out=np.zeros_like(W)
    for t in range(len(W)):
        H=W[:t]; mu=(H.sum(0)+k*gm)/(t+k); var=(((H-mu)**2).sum(0)+k*gv)/(t+k); out[t]=(W[t]-mu)/np.sqrt(var)
    return out, O
def zca(W,alpha=0.1):
    mu=W.mean(0); X=W-mu; n=len(W); S_g=X@X.T/n; lam,U=np.linalg.eigh(S_g); lam=np.maximum(lam,0)
    l0=alpha*float((X**2).sum()/n/W.shape[1]); keep=lam>1e-8*lam.max(); V=(X.T@U[:,keep])/np.sqrt(lam[keep]*n)  # d x r orthonormal
    f=1/np.sqrt(lam[keep]+l0)-1/np.sqrt(l0)
    def apply(Y): return Y/np.sqrt(l0)+((Y@V)*f)@V.T
    return mu, apply
def t_c2(W,O=None): mu,ap=zca(W); return ap(W-mu), O
def t_c2s(W,O=None): mu,ap=zca(W); return ap(W-mu), (None if O is None else ap(O))
TR={'(a) 原始':t_raw,'(b1) 减本流在线均值（只用之前的段）':t_b1,'(b2) 减本流全部段均值（答题时）':t_b2,'(c1) 在线对角白化':t_c1,'(c2) 收缩白化（答题时，段一侧）':t_c2,'(c2s) 收缩白化（段与选项两侧）':t_c2s}
def top1(C,gt): b=C.max(0); return int(b[gt]>np.delete(b,gt).max())
def run_val(name,f):
    res=dict(ev=0,evx=0,all=0,allx=0,b34=0,w41=0); cos=[]; Ws={}
    for t in VAL['W']: Ws[t]=f(VAL['W'][t])[0]
    for t in set(q['stream'] for q in VAL['Q']):
        Wo=Ws[t]; Wx=by_prop(Ws[VAL['partner'][t]],len(Wo)); cos.append(float((nrm(Wo)*nrm(Wx)).sum(1).mean()))
    for q in VAL['Q']:
        t=q['stream']; Wo=VAL['W'][t]; _,Ot=f(Wo,q['O']); Wo=Ws[t]; Wx=by_prop(Ws[VAL['partner'][t]],len(Wo))
        if name.startswith('(c2s)'): _,Ox=t_c2s(VAL['W'][VAL['partner'][t]],q['O'])
        else: Ox=q['O']
        Co=nrm(Wo)@nrm(Ot).T; Cx=nrm(Wx)@nrm(Ox).T; ev=q['ev']; g=q['gt']
        e=top1(Co[ev],g); res['ev']+=e; res['evx']+=top1(Cx[ev],g); res['all']+=top1(Co,g); res['allx']+=top1(Cx,g); res['b34']+=e*q['b34']; res['w41']+=e*(1-q['csv_keep2_own'])
    tg=sorted(set(q['stream'] for q in VAL['Q'])); nn,wc=nnrate({t:Ws[t] for t in tg})
    P(f"| 验证 | {name} | {res['ev']} / 别的视频 {res['evx']} | {res['all']} / {res['allx']} | {res['b34']}/34 | {res['w41']}/41 | {np.mean(cos):.3f} | {nn:.3f} | {wc:.3f} |")
    return Ws
def nnrate(Ws,excl=2):
    keys=list(Ws); X=np.concatenate([nrm(Ws[k]) for k in keys]); vid=np.concatenate([[i]*len(Ws[k]) for i,k in enumerate(keys)]); pos=np.concatenate([np.arange(len(Ws[k])) for k in keys])
    S=X@X.T; same=(vid[:,None]==vid[None,:]); S[same&(np.abs(pos[:,None]-pos[None,:])<=excl)]=-9
    nn=np.argmax(S,1); rate=float((vid[nn]==vid).mean())
    wc=np.mean([float((nrm(Ws[k])@nrm(Ws[k]).T)[~np.eye(len(Ws[k]),dtype=bool)].mean()) for k in keys])
    return rate,wc
def groups(v,W): return np.stack([W[a:b+1].mean(0) for a,b in zip(LV['gf'][v],LV['gl'][v])])
def run_lv(name,f):
    Ws={v:f(LV['W'][v])[0] for v in LV['W']}; res=dict(g=0,gx=0,t30=0,t30x=0,all=0,b43=0,w150=0,g43=0); cos=[]
    for v in Ws:
        u=LV['other'][v]; n=len(Ws[v]); Wx=Ws[u][np.arange(n)%len(Ws[u])]; cos.append(float((nrm(Ws[v])*nrm(Wx)).sum(1).mean()))
    Gs={v:groups(v,Ws[v]) for v in Ws}; Gx={}
    for v in Ws:
        u=LV['other'][v]; n=len(Ws[v]); Gx[v]=groups(v,Ws[u][np.arange(n)%len(Ws[u])])
    for q in LV['Q']:
        v=q['video']; g=q['gt']; O=q['O']; _,Ot=f(LV['W'][v],O)
        if name.startswith('(c2s)'):
            u=LV['other'][v]; _,Ox=t_c2s(LV['W'][u],O)
        else: Ox=O
        n=len(Ws[v]); u=LV['other'][v]; Wx=Ws[u][np.arange(n)%len(Ws[u])]
        Co=nrm(Gs[v])@nrm(Ot).T; Cx=nrm(Gx[v])@nrm(Ox).T; C30=nrm(Ws[v])@nrm(Ot).T; C30x=nrm(Wx)@nrm(Ox).T
        e=top1(Co[q['hit']],g); e30=top1(C30[q['h30']],g); res['g']+=e; res['gx']+=top1(Cx[q['hit']],g); res['t30']+=e30; res['t30x']+=top1(C30x[q['h30']],g); res['all']+=top1(Co,g)
        own_wrong=int(np.argmax(q['lg']['own'])!=g); res['w150']+=e30*own_wrong; q.setdefault('raw30',e30) 
        if q['raw30'] and own_wrong and q['clip']: res['b43']+=e30; res['g43']+=e
    nn,wc=nnrate(Ws)
    P(f"| LVBench | {name} | 30 秒段 {res['t30']} / 别的视频 {res['t30x']}；合并组 {res['g']} / {res['gx']} | {res['all']} | 30 秒段 {res['b43']}/43，合并组 {res['g43']}/43 | {res['w150']}/150 | {np.mean(cos):.3f} | {nn:.3f} | {wc:.3f} |")
if __name__=='__main__':
    P('| 数据 | 空间 | 证据段把正确选项排第一（本视频 / 别的视频同槽位） | 所有段取最大排第一（本视频 / 别的视频） | 难点 1 题组（验证 34 / LVBench 43） | 读段答错的题中（验证 41 / LVBench 150） | 同槽位跨视频余弦 | 最近邻属同一视频（排除自身 ±2 段） | 同一视频段间平均余弦 |')
    P('|---|---|---|---|---|---|---|---|---|')
    for k,f in TR.items(): run_val(k,f)
    for k,f in TR.items(): run_lv(k,f)

