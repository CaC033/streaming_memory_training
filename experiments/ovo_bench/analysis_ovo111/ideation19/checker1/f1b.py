
from cm import *
import torch, torch.nn.functional as Fn
torch.manual_seed(0)
# (1) bias-free projector with fresh random init (default nn.Linear init), LN + GELU + RMS, demeaned input
l1=torch.nn.Linear(2048,2048,bias=False); l2=torch.nn.Linear(2048,8*2048,bias=False)
def f(x,gelu=True):
    x=torch.as_tensor(np.asarray(x,np.float32)); h=Fn.layer_norm(x,(2048,)); h=l1(h); h=Fn.gelu(h) if gelu else h; h=l2(h).view(-1,8,2048)
    return (h/h.pow(2).mean(-1,keepdim=True).add(1e-6).sqrt()).detach().numpy()
def rho_tok(S): return np.mean([ (lambda X:(X.mean(0)**2).sum()/(X**2).sum(1).mean())(S[:,i]) for i in range(S.shape[1])])
streams=[VAL['streams'][k]['Wo'].astype(np.float32) for k in sorted(VAL['streams'])]+[LVB['videos'][k]['Wo'].astype(np.float32) for k in sorted(LVB['videos'])]
for g in (True,False):
    So=np.concatenate([f(W,g) for W in streams]); Sd=np.concatenate([f(W-W.mean(0),g) for W in streams])
    print(f'随机初始化、无偏置投影（GELU={g}）：原始输入 同位置公共能量 {rho_tok(So):.3f}；减本流均值输入 {rho_tok(Sd):.3f}')
# (2) readout residual under current attention (LVB att dumps): attention deviation from uniform
G=51
rows=[]
for q in LQ:
    d=LVB['q'][q]; v=LVB['videos'][d['video']]; A=d['att_own']; gates=np.abs(v['gates'])  # (6,8,51), (6,8)
    nG=len(v['gf']); A=A[:,:,:nG]; dev=A-1.0/nG; w=gates/gates.sum()
    pos=np.clip(dev,0,None); tot=(w[:,:,None]*pos).sum()
    ev=d['evg']; last=nG-1
    rows.append(((w[:,:,None]*pos)[:,:,ev].sum()/tot, (w[:,:,None]*pos)[:,:,last].sum()/tot, len(ev)/nG, nG))
r=np.array(rows)
print(f'LVB 314 题，门加权后“高于均匀的注意力”里：证据组占 {r[:,0].mean():.3f}（按组数应为 {r[:,2].mean():.3f}），最后一组占 {r[:,1].mean():.3f}（按组数应为 {np.mean(1/r[:,3]):.3f}）')
# (3) WeMM-space proxy of the mean-subtracted readout: sum_g (a_g-1/G)(e_g - mean e), gate-weighted over layer/head
def proxy(q,which):
    d=LVB['q'][q]; v=LVB['videos'][d['video']]; W=v['Wo' if which=='own' else 'Wx'].astype(np.float32)
    Gv=np.stack([W[a:b+1].mean(0) for a,b in zip(v['gf'],v['gl'])]); nG=len(Gv); A=(d['att_own'] if which=='own' else d['att_other'])[:,:,:nG]
    w=np.abs(v['gates']); dev=(w[:,:,None]*(A-1.0/nG)).sum((0,1))/w.sum()
    rr=dev@(Gv-Gv.mean(0)); O=nrm(d['O']); return int(np.argmax(nrm(rr)@O.T)==d['gt'])
for which in ('own','other'):
    print(f'减均值读出的 WeMM 空间近似（现有注意力）把正确选项排第一: LVB 314 {which}: {sum(proxy(q,which) for q in LQ)}  KEY43: {sum(proxy(q,which) for q in KEY43)}')

