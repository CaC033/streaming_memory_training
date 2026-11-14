
import torch, torch.nn as nn, torch.nn.functional as Fn
from p3 import *
torch.set_grad_enabled(False); torch.set_num_threads(8)
class Proj100(nn.Module):
    def __init__(s, scale, m=8, din=2048, hid=2048, dout=2048):
        super().__init__(); s.m=m; s.dout=dout; s.ln=nn.LayerNorm(din, elementwise_affine=False); s.l1=nn.Linear(din,hid); s.l2=nn.Linear(hid,m*dout); s.gain=nn.Parameter(torch.ones(dout)); s.scale=scale
    def forward(s,x):
        h=s.l2(Fn.gelu(s.l1(s.ln(x)))).view(-1,s.m,s.dout); return h/h.pow(2).mean(-1,keepdim=True).add(1e-6).sqrt()*s.scale*s.gain
ck=torch.load(f'{B}/results/r111/train/val_step150.pt',map_location='cpu',weights_only=False); p=Proj100(float(ck['VIS_RMS'])); p.load_state_dict({k:ck[k].float() for k in ('gain','l1.weight','l1.bias','l2.weight','l2.bias')}); p.eval()
def cos(a,b): a=a/a.norm(dim=-1,keepdim=True); b=b/b.norm(dim=-1,keepdim=True); return (a*b).sum(-1)
def stats(so,sx,tg):
    A=torch.cat([so[t] for t in tg]); mu=A.mean(0,keepdim=True)
    common=float((mu.pow(2).sum(-1)/A.pow(2).sum(-1).mean(0)).mean())
    within=np.mean([float(cos(so[t][:,None],so[t][None,:])[~torch.eye(len(so[t]),dtype=bool)].mean()) for t in tg])
    between=np.mean([float(cos(so[a][:,None],so[b][None,:]).mean()) for i,a in enumerate(tg) for b in tg[i+1:]])
    ox=np.mean([float(cos(so[t],sx[t]).mean()) for t in tg])
    return common,within,between,ox
P('| 数据 | 投影网络输入空间 | 输出公共方向能量占比 | 同一流段间余弦 | 不同流之间余弦 | 本视频段与同槽位别的视频段余弦 |'); P('|---|---|---|---|---|---|')
tg=sorted(set(q['stream'] for q in VAL['Q']))
for k in ('(a) 原始','(b1) 减本流在线均值（只用之前的段）','(b2) 减本流全部段均值（答题时）','(c1) 在线对角白化','(c2) 收缩白化（答题时，段一侧）'):
    f=TR[k]; W={t:torch.from_numpy(f(VAL['W'][t])[0].astype(np.float32)) for t in VAL['W']}
    so={t:p(W[t]) for t in tg}; sx={t:p(torch.from_numpy(by_prop(W[VAL['partner'][t]].numpy(),len(W[t])))) for t in tg}
    P(f'| 验证 20 条流 | {k} | '+' | '.join(f'{x:.3f}' for x in stats(so,sx,tg))+' |')
vids=list(LV['W'])
for k in ('(a) 原始','(b1) 减本流在线均值（只用之前的段）','(c1) 在线对角白化'):
    f=TR[k]; W={v:torch.from_numpy(f(LV['W'][v])[0].astype(np.float32)) for v in vids}
    so={v:p(W[v]) for v in vids}; sx={}
    for v in vids:
        u=LV['other'][v]; n=len(W[v]); sx[v]=p(W[u][torch.arange(n)%len(W[u])])
    P(f'| LVBench 20 个视频（30 秒段，未合并） | {k} | '+' | '.join(f'{x:.3f}' for x in stats(so,sx,vids))+' |')

