
from cm import *
import torch, torch.nn.functional as Fn
torch.set_num_threads(8)
def proj(path):
    ck=torch.load('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/'+path,map_location='cpu',weights_only=False); sc=float(ck['VIS_RMS']); sd={k:v.float() for k,v in ck.items() if k!='VIS_RMS'}
    def f(x):
        x=torch.as_tensor(np.asarray(x,np.float32))
        h=Fn.layer_norm(x,(2048,)); h=Fn.gelu(h@sd['l1.weight'].T+sd['l1.bias']); h=(h@sd['l2.weight'].T+sd['l2.bias']).view(-1,8,2048)
        return (h/h.pow(2).mean(-1,keepdim=True).add(1e-6).sqrt()*sc*sd['gain']).numpy()
    return f
def online_dev(W):
    cs=np.cumsum(W,0)/np.arange(1,len(W)+1)[:,None]; return W-cs
def white(W): m=W.mean(0); sd=W.std(0)+1e-3; return (W-m)/sd
streams=[(VAL['streams'][k]['Wo'].astype(np.float32),VAL['streams'][k]['Wx'].astype(np.float32)) for k in sorted(VAL['streams'])]+[(LVB['videos'][k]['Wo'].astype(np.float32),LVB['videos'][k]['Wx'].astype(np.float32)) for k in sorted(LVB['videos'])]
GM=np.concatenate([a for a,b in streams]).mean(0)
conds={'原始':lambda W:W,'减本流最终均值':lambda W:W-W.mean(0),'减本流在线均值':online_dev,'本流白化(最终均值方差)':white,'减全局均值':lambda W:W-GM}
def rho(S):  # S: N x 8 x 2048
    X=S.reshape(-1,S.shape[-1]); m=X.mean(0); return float((m**2).sum()/(X**2).sum(1).mean())
def rho_tok(S): return np.mean([rho(S[:,i:i+1]) for i in range(S.shape[1])])
print('输入端（WeMM 向量本身）公共方向能量占比:', {k:round(rho(np.stack([fn(a) for a,b in streams]).reshape(-1,1,2048)) if False else rho(np.concatenate([fn(a) for a,b in streams])[:,None,:]),3) for k,fn in conds.items()})
for ck in ('results/r111/train/val_step0.pt','results/r111/train/val_step150.pt'):
    f=proj(ck); z=f(np.zeros((1,2048)))
    print('\n检查点',ck)
    print('| 输入 | 投影后公共方向能量占比(全部token) | 同位置token占比均值 | 同槽位本视频vs别的视频余弦 | 与全0输入输出的余弦 |')
    for k,fn in conds.items():
        So=np.concatenate([f(fn(a)) for a,b in streams]); Sx=np.concatenate([f(fn(b)) for a,b in streams])
        cx=float(np.mean((nrm(So.reshape(-1,2048))*nrm(Sx.reshape(-1,2048))).sum(1)))
        cz=float(np.mean((nrm(So)*nrm(np.broadcast_to(z,So.shape))).sum(-1)))
        print(f'| {k} | {rho(So):.3f} | {rho_tok(So):.3f} | {cx:.3f} | {cz:.3f} |')
    S0=np.concatenate([f(a) for a,b in streams])
    print('全0输入输出 RMS / 原始输入输出 RMS:', round(float(np.sqrt((z**2).mean())/np.sqrt((S0**2).mean())),3))
# first-segment zero deviation under online mean
ev0_l=sum(1 for q in LQ if 0 in set(LVB['q'][q]['ev30'].tolist())); ev0_v=sum(1 for q in VQ if 0 in VAL['q'][q]['ev'])
print('\n证据含第 1 段（在线均值下偏差恒为 0）的题数: LVB',ev0_l,'/314  val',ev0_v,'/209')
# WeMM ranking at evidence segment under conditions
def rank_rate(Q,set_,fn,center_opt=False,which='Wo'):
    k=0
    for q in Q:
        d=(LVB if set_=='lvb' else VAL)['q'][q]
        W=(LVB['videos'][d['video']] if set_=='lvb' else VAL['streams'][d['stream']])[which].astype(np.float32)
        ev=d['ev30'] if set_=='lvb' else d['ev']
        S=fn(W)[ev]; O=nrm(d['O']); O=O-O.mean(0) if center_opt else O
        k+=int(np.argmax((nrm(S+1e-9)@nrm(O).T).max(0))==d['gt'])
    return k
print('\n| 去均值方式 | 选项去中心 | LVB 314 本视频 | LVB 314 别的视频同槽位 | KEY43 本视频 | val 209 本视频 | val 209 别的视频 | VAL34 本视频 |')
for k,fn in conds.items():
    for co in (False,True):
        print(f"| {k} | {co} | {rank_rate(LQ,'lvb',fn,co)} | {rank_rate(LQ,'lvb',fn,co,'Wx')} | {rank_rate(KEY43,'lvb',fn,co)} | {rank_rate(VQ,'val',fn,co)} | {rank_rate(VQ,'val',fn,co,'Wx')} | {rank_rate(VAL34,'val',fn,co)} |")

