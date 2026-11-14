
import json, glob, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from safetensors import safe_open
torch.set_grad_enabled(False)
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=f'{B}/analysis_ovo111/mechanism_repr'; TR=f'{B}/results/r111/train'
FULL=[3,7,11,15,19,23]; L=[]; P=L.append; OUT={}
class Proj100(nn.Module):
    def __init__(s, scale, m=8, din=2048, hid=2048, dout=2048):
        super().__init__(); s.m=m; s.dout=dout; s.ln=nn.LayerNorm(din, elementwise_affine=False); s.l1=nn.Linear(din,hid); s.l2=nn.Linear(hid,m*dout); s.gain=nn.Parameter(torch.ones(dout)); s.scale=scale
    def forward(s,x):
        h=s.l2(Fn.gelu(s.l1(s.ln(x)))).view(-1,s.m,s.dout); return h/h.pow(2).mean(-1,keepdim=True).add(1e-6).sqrt()*s.scale*s.gain
def load(path):
    ck=torch.load(path,map_location='cpu',weights_only=False); sc=float(ck['VIS_RMS']); p=Proj100(sc); p.load_state_dict({k:ck[k].float() for k in ('gain','l1.weight','l1.bias','l2.weight','l2.bias')}); p.eval(); return p, ck
picks=json.load(open(f'{B}/results/r111/val_pick.json'))['targets']; SV={s['target']:s for s in json.load(open(f'{B}/data/vmt/streams_val2.json'))}
partner={}
for f in glob.glob(f'{TR}/diag_step150/*.jsonl'):
    for l in open(f):
        r=json.loads(l)
        if r['kind']=='stream': partner[r['target']]=r['partner']
def tiles(pc): z=np.load(f"{B}/results/r106/tiles/{pc['stem']}.npz" if pc['source']=='Panda-70M' else f"{B}/results/r111/tiles/{pc['stem']}.npz"); return z['tile'].astype(np.float32)[:pc['nseg']]
def W_of(s): return torch.from_numpy(np.concatenate([tiles(pc) for pc in s['pieces']]))
def by_prop(Wp,nT): return Wp[torch.clamp((torch.arange(nT).float()*len(Wp)/nT).floor().long(),max=len(Wp)-1)]
tg=[t for t in picks if t in partner]; P(f'# C 投影层输出（软 token，写入前的输入）在 CPU 上重算：{len(tg)} 条验证流（第 150 步诊断的流和对照伙伴）')
miss=[t for t in tg if partner[t] not in SV]; P(f'- 伙伴流不在 streams_val2.json 的：{miss}')
WO={t:W_of(SV[t]) for t in tg}; WX={t:by_prop(W_of(SV[partner[t]]),len(WO[t])) for t in tg if partner[t] in SV}
def cos(a,b): a=a/a.norm(dim=-1,keepdim=True); b=b/b.norm(dim=-1,keepdim=True); return (a*b).sum(-1)
def stats(f, name):
    so={t:f(WO[t]) for t in tg}; sx={t:f(WX[t]) for t in WX}
    A=torch.cat([so[t] for t in tg]); mu=A.mean(0,keepdim=True)
    common=float((mu.pow(2).sum(-1)/A.pow(2).sum(-1).mean(0)).mean())
    within=np.mean([float(cos(so[t][:,None],so[t][None,:])[~torch.eye(len(so[t]),dtype=bool)].mean()) for t in tg])
    tl=list(so); between=np.mean([float(cos(so[a][:,None],so[b][None,:]).mean()) for i,a in enumerate(tl) for b in tl[i+1:]])
    ox=np.mean([float(cos(so[t],sx[t]).mean()) for t in WX]); rel=np.mean([float(((so[t]-sx[t]).norm(dim=-1)/so[t].norm(dim=-1)).mean()) for t in WX])
    Ac=(A-mu).reshape(-1,A.shape[-1]); sv=torch.linalg.svdvals(Ac); pr=float(sv.pow(2).sum()**2/sv.pow(4).sum())
    zero=f(torch.zeros(1,2048)); zc=float(cos(zero,mu).mean()); zrel=float(((zero-mu).norm(dim=-1)/mu.norm(dim=-1)).mean())
    tokc=float(cos(A[:,:,None],A[:,None,:]).mean())   # similarity between the 8 token slots of a segment
    P(f'| {name} | {common:.3f} | {within:.3f} | {between:.3f} | {ox:.3f} | {rel:.3f} | {pr:.1f} | {zc:.3f} | {zrel:.2f} | {tokc:.3f} |')
    return dict(common=common,within=within,between=between,own_other=ox,rel=rel,pr=pr,zero_cos=zc,zero_rel=zrel,tok=tokc)
P('| 对象 | 共同成分能量占比（所有段的平均向量） | 同一流不同段的余弦 | 不同流之间的余弦 | 本视频段与同槽位别的视频段的余弦 | 本视频−别的视频的相对距离 | 去掉平均后的有效维数 | 全 0 输入与平均向量的余弦 | 全 0 输入离平均向量的相对距离 | 一段内 8 个 token 之间的余弦 |')
P('|---|---|---|---|---|---|---|---|---|---|')
ln=nn.LayerNorm(2048,elementwise_affine=False)
OUT['wemm_raw']=stats(lambda W: W[:,None,:], 'WeMM 段向量（原始）')
OUT['wemm_ln']=stats(lambda W: ln(W)[:,None,:], 'WeMM 段向量（层归一化后，投影层的输入）')
for st in ('val_step0','val_step50','val_step100','val_step150'):
    p,_=load(f'{TR}/{st}.pt'); OUT[st]=stats(lambda W: p(W), f'投影层输出 {st}')
# relative change of projector between step 0 and 150
p0,c0=load(f'{TR}/val_step0.pt'); p1,c1=load(f'{TR}/val_step150.pt')
P(''); P('- 投影层参数相对变化（第 0 → 150 步，Frobenius）：'+'，'.join(f"{k} {float((c1[k].float()-c0[k].float()).norm()/c0[k].float().norm()):.4f}" for k in ('l1.weight','l2.weight','l2.bias','gain')))
dd=[float(((p1(WO[t])-p0(WO[t])).norm(dim=-1)/p0(WO[t]).norm(dim=-1)).mean()) for t in tg]; P(f'- 同一输入，第 150 步与第 0 步投影层输出的相对距离（平均）{np.mean(dd):.4f}')
# LoRA size vs base weights
h=safe_open('/data/gpfs/projects/punim2888/models/Qwen3.5-2B/model.safetensors-00001-of-00001.safetensors','pt')
P(''); P('## LoRA 增量（只在写软 token 时生效）的大小：scale·B·A 与原 k_proj / v_proj 权重之比')
P('| 层 | 第 50 步 k | 第 100 步 k | 第 150 步 k | 第 150 步 v | 第 150 步 k 增量的最大奇异值 / 原权重最大奇异值 | 第 150 步 v 同左 |'); P('|---|---|---|---|---|---|---|')
cks={s:torch.load(f'{TR}/val_step{s}.pt',map_location='cpu',weights_only=False) for s in ('50','100','150')}
for li in FULL:
    Wk=h.get_tensor(f'model.language_model.layers.{li}.self_attn.k_proj.weight').float(); Wv=h.get_tensor(f'model.language_model.layers.{li}.self_attn.v_proj.weight').float()
    def dW(ck,nm): return ck[f'lora.{li}.{nm}.B'].float()@ck[f'lora.{li}.{nm}.A'].float()   # alpha/r = 1
    row=[float(dW(cks[s],'k_proj').norm()/Wk.norm()) for s in ('50','100','150')]+[float(dW(cks['150'],'v_proj').norm()/Wv.norm())]
    sk=float(torch.linalg.svdvals(dW(cks['150'],'k_proj'))[0]/torch.linalg.svdvals(Wk)[0]); sv_=float(torch.linalg.svdvals(dW(cks['150'],'v_proj'))[0]/torch.linalg.svdvals(Wv)[0])
    P(f'| {li} | ' + ' | '.join(f'{x:.4f}' for x in row) + f' | {sk:.4f} | {sv_:.4f} |'); OUT[f'lora_{li}']=row+[sk,sv_]
# gates over checkpoints
P(''); P('## 门值随训练（|g| 平均 / 最大，正门个数）')
for s in ('0','50','100','150'):
    g=torch.load(f'{TR}/val_step{s}.pt',map_location='cpu',weights_only=False)['gate.g'].float(); P(f'- 第 {s} 步：|g| 平均 {float(g.abs().mean()):.4f}，最大 {float(g.abs().max()):.3f}，正 {int((g>0).sum())} / 负 {int((g<0).sum())}；各层 |g| 之和 ' + '，'.join(f'{li}:{float(g[j].abs().sum()):.2f}' for j,li in enumerate(FULL)))
# zero-read remaining-part on the hard set (content-free reference)
rows=[json.loads(l) for f in sorted(glob.glob(f'{TR}/diag_step150/*.jsonl')) for l in open(f)]; Q=[r for r in rows if r['kind']=='q']
def cen(x): x=np.asarray(x,float); return x-x.mean()
def marg(x,gt): x=np.asarray(x,float); return x[gt]-np.delete(x,gt).mean()
P(''); P('## 难题（只给问题答错且不读片段也答错）上，去掉“放大原有偏好”后各读法对正确选项的推动（不去全局偏置；2K 保留）')
for bud in ('2048','8192'):
    qo=np.array([np.argmax(r['lg']['qonly'])==r['gt'] for r in Q]); rn=np.array([np.argmax(r['lg'][f'none_{bud}'])==r['gt'] for r in Q]); hm=(~qo)&(~rn)
    out=[]
    for k in ('own','other','mean','zero'):
        v=[]
        for r in np.array(Q)[hm]:
            c=cen(r['lg'][f'none_{bud}']); d=cen(r['lg'][f'{k}_{bud}'])-c; a=np.dot(d,c)/max(np.dot(c,c),1e-9); v.append(marg(d-a*c,r['gt']))
        out.append(f'{k} {np.mean(v):+.3f}')
    P(f'- {int(bud)//1024}K（{hm.sum()} 题）：'+'，'.join(out))
json.dump(OUT,open(f'{OD}/a111c_out.json','w'),indent=1); open(f'{OD}/a111c_out.md','w').write('\n'.join(L)+'\n'); print('\n'.join(L))

