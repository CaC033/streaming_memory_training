
from cm import *
from scipy.stats import spearmanr
def get(set_,q,which='Wo'):
    d=(LVB if set_=='lvb' else VAL)['q'][q]; W=(LVB['videos'][d['video']] if set_=='lvb' else VAL['streams'][d['stream']])[which].astype(np.float32)
    ev=d['ev30'] if set_=='lvb' else np.array(d['ev']); return d,W,ev
def addr(set_,Q,which='Wo',k=2,mode='exp4'):
    hit_c=0; hit_long=0; gaps=[]; n=0
    for q in Q:
        d,W,ev=get(set_,q,which); O=nrm(d['O'])
        if mode=='exp4': S=nrm(W-W.mean(0)); T=nrm(O-O.mean(0)); C=S@T.T
        elif mode=='vqa4': S=nrm(W); C=S@O.T-(nrm(W.mean(0))@O.T)[None]
        else: C=nrm(W)@O.T
        gt=d['gt']; top=np.argsort(-C[:,gt])[:k]; hit_c+=int(len(set(top)&set(ev.tolist()))>0)
        L=[len(o) for o in d['options']]; jl=int(np.argmax(L)); topl=np.argsort(-C[:,jl])[:k]; hit_long+=int(len(set(topl)&set(ev.tolist()))>0)
        ne=np.setdiff1d(np.arange(len(W)),ev); gaps.append(C[ev,gt].max()-C[ne,gt].max() if len(ne) else np.nan); n+=1
    g=np.array(gaps); return hit_c,hit_long,n,np.nanmedian(g),np.mean(g>0),np.nanmedian(np.abs(g))
print('| 集合 | 寻址方式 | 正确选项前2段含证据 | 最长选项前2段含证据 | 前1段含证据(正确选项) | 证据段−最佳非证据段 余弦差 中位数 | 差>0 比例 | 段数中位数 |')
for set_,Q,nm in (('lvb',KEY43,'KEY43'),('lvb',LQ,'LVB314'),('val',VAL34,'VAL34'),('val',VQ,'val209')):
    for mode in ('exp4','vqa4','raw'):
        h,hl,n,mg,fp,_=addr(set_,Q,'Wo',2,mode); h1,_,_,_,_,_=addr(set_,Q,'Wo',1,mode)
        nseg=np.median([len(get(set_,q)[1]) for q in Q])
        print(f'| {nm} | {mode} | {h}/{n} | {hl}/{n} | {h1}/{n} | {mg:+.4f} | {fp:.2f} | {nseg:.0f} |')
# tau for ln n gap
d=[]
for q in LQ:
    dd,W,ev=get('lvb',q); O=nrm(dd['O']); C=nrm(W-W.mean(0))@nrm(O-O.mean(0)).T; d.append(C[:,dd['gt']].std())
print('LVB 正确选项对各段余弦（去中心）的段间标准差 中位数', round(float(np.median(d)),4), '=> 要让 1 个标准差 ≥ ln(51)=3.93 需 τ ≈', round(float(np.median(d))/3.93,4))
# strength channel vs simple late fusion
def strength(W,O,tau,theta):
    C=(nrm(W-W.mean(0))@nrm(O-O.mean(0)).T)/tau; lse=np.log(np.exp(C-C.max(0)).sum(0))+C.max(0)
    s=1/(1+np.exp(-(lse-theta))); return s-s.mean()
def simple(W,O): z=(nrm(W-W.mean(0))@nrm(O).T).max(0); return z-z.mean()
for tau in (0.005,0.01,0.02):
    ag=[];rs=[]
    for q in LQ:
        dd,W,_=get('lvb',q); C0=(nrm(W-W.mean(0))@nrm(dd['O']-dd['O'].mean(0)).T)/tau; th=np.median(np.log(np.exp(C0-C0.max(0)).sum(0))+C0.max(0))
        a=strength(W,dd['O'],tau,th); b=simple(W,dd['O']); ag.append(np.argmax(a)==np.argmax(b)); rs.append(spearmanr(a,b)[0])
    print(f'τ={tau}: 空槽强度通道与“最大相似度晚融合”特征 argmax 一致 {np.mean(ag):.3f}，Spearman 中位数 {np.nanmedian(rs):.3f}')
# value content from r112 (ovo-111 ckpt): evidence own at natural attention
VS=np.array([VAL['q'][q]['stream'] for q in VQ])
L=lambda q,k: np.asarray(VAL['q'][q]['lg112'][k],float)
for a,b in (('evonly_m_2048','mean_2048'),('evonly_x_2048','other_2048'),('own_2048','evx_2048'),('own_2048','far_2048')):
    ca=np.array([right(L(q,a),VAL['q'][q]['gt']) for q in VQ]); cb=np.array([right(L(q,b),VAL['q'][q]['gt']) for q in VQ])
    same=np.mean([np.argmax(L(q,a))==np.argmax(L(q,b)) for q in VQ])
    v34=[VQ.index(q) for q in VAL34]
    mg=lambda k,q: L(q,k)[VAL['q'][q]['gt']]-np.max(np.delete(L(q,k),VAL['q'][q]['gt']))
    dm=np.array([mg(a,q)-mg(b,q) for q in VQ])
    print(f'{a} vs {b}: 答对 {ca.sum()} vs {cb.sum()}，差 {fmt(boot(ca-cb,VS))}；选同一答案 {same:.3f}；VAL34 {ca[v34].sum()} vs {cb[v34].sum()}；正确字母 margin 差均值 {dm.mean():+.3f}')
# zero vs none (diag) on 209
cz=np.array([right(VAL['q'][q]['lg']['zero_2048'],VAL['q'][q]['gt']) for q in VQ]); cn=np.array([right(VAL['q'][q]['lg']['none_2048'],VAL['q'][q]['gt']) for q in VQ]); cm_=np.array([right(VAL['q'][q]['lg']['mean_2048'],VAL['q'][q]['gt']) for q in VQ])
print('diag 209: 全0输入段',cz.sum(),'不读',cn.sum(),'平均段',cm_.sum(),' 全0与不读选同一答案比例',np.mean([np.argmax(VAL['q'][q]['lg']['zero_2048'])==np.argmax(VAL['q'][q]['lg']['none_2048']) for q in VQ]).round(3))

