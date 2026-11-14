
import numpy as np, glob, json, pickle
from p3 import B, OD, VAL, LV, nrm, by_prop, top1, P, used
rng=np.random.default_rng(0)
vstems=set(q['stem'] for q in VAL['Q'])|used
fs=[f for f in sorted(glob.glob(f'{B}/results/r111/text/*.npz')) if f.split('/')[-1][:-4] not in vstems]
X=np.concatenate([np.load(f)['tqo'] for f in fs]).astype(np.float32); X=nrm(X)
sel=rng.choice(len(X),min(30000,len(X)),replace=False); X=X[sel]
P(f'- 代用短语库：{len(fs)} 个训练视频的“问题+选项”文字向量，随机取 {len(X)} 条（真正的短语库不存在）')
def recon(W,k=8,common=0.3):
    S=nrm(W)@X.T; top=np.argsort(-S,1)[:,:k]
    cnt=np.bincount(top.ravel(),minlength=len(X)); bad=cnt>common*len(W)
    out=[]
    for i in range(len(W)):
        ids=[j for j in np.argsort(-S[i])[:4*k] if not bad[j]][:k]; out.append(X[ids].mean(0))
    return np.array(out), bad.sum()
def run(k):
    res=dict(v=0,vx=0,l=0,lx=0,lraw=0,b43=0); nb=[]
    RW={v:recon(LV['W'][v],k) for v in LV['W']}
    for q in LV['Q']:
        v=q['video']; u=LV['other'][v]; n=len(LV['W'][v]); Wr=RW[v][0]; Wx=RW[u][0][np.arange(n)%len(RW[u][0])]; O=nrm(q['O']); g=q['gt']
        e=top1(nrm(Wr[q['h30']])@O.T,g); res['l']+=e; res['lx']+=top1(nrm(Wx[q['h30']])@O.T,g); raw=top1(nrm(LV['W'][v][q['h30']])@O.T,g); res['lraw']+=raw
        if raw and q['clip'] and np.argmax(q['lg']['own'])!=g: res['b43']+=e
    VR={t:recon(VAL['W'][t],k) for t in VAL['W']}
    for q in VAL['Q']:
        t=q['stream']; Wr=VR[t][0]; Wx=by_prop(VR[VAL['partner'][t]][0],len(Wr)); O=nrm(q['O']); g=q['gt']
        res['v']+=top1(nrm(Wr[q['ev']])@O.T,g); res['vx']+=top1(nrm(Wx[q['ev']])@O.T,g)
    P(f"| k={k} | LVBench 30 秒证据段：原始 {res['lraw']}，转短语后 {res['l']}，别的视频转短语 {res['lx']}；难点 1 的 43 题中保留 {res['b43']} | 验证 209：转短语后 {res['v']}（原始 189），别的视频 {res['vx']} | 每流去掉的公共条目平均 {np.mean([b for _,b in RW.values()]):.1f} |")
for k in (4,8,16): run(k)

