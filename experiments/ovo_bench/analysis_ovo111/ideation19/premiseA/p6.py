
import numpy as np, p4, p1
from p1 import val_recs, lv_recs, P, zc
p4.TAU=[0.005,0.01,0.02,0.05,0.1,0.2,0.5]
import collections
for name,kind,R in (('验证 2K 保留','val',val_recs('2048','')),('LVBench 314','lv',lv_recs())):
    cl=np.array([r['cl'] for r in R]); base=np.array([int(np.argmax(r['lg']['none'])==r['gt']) for r in R],float)
    po,pk=p4.lovo(R,p4.correct_tensor(R,p4.segsets(R,kind,'all')))
    ctr=np.mean([p4.lovo(R,p4.correct_tensor(R,p4.segsets(R,kind,'all',seed=100+s)))[0] for s in range(5)],0)
    P(f'- F4 τ 网格扩到 0.5，{name}：答对 {po.sum():.0f}，比不读 {p4.cb(po-base,cl)}，比对照 {p4.cb(po-ctr,cl)}，对照 {ctr.sum():.1f}，常选参数 {collections.Counter(pk).most_common(2)}')
# order-averaged F2 on val (r112 @o1..o3)
def oavg(q,read,bud='2048'):
    lg=q['lg']; n=len(q['options']); acc=[np.array(lg[f'{read}_{bud}'],float)]
    for k in range(1,n):
        key=f'{read}@o{k}_{bud}'
        if key in lg: s=np.array(lg[key],float); acc.append(np.array([s[(j-k)%n] for j in range(n)]))
    return np.mean(acc,0), len(acc)
R=val_recs('2048',''); ns=[]
for r in R:
    for rd in ('none','own','other','mean'): r['lg'][rd],m=oavg(r['q'],rd)
    ns.append(m)
P(f'- 换序平均：每题用到的顺序数 {collections.Counter(ns)}')
V={'F2 本视频−平均段':('own','mean'),'F2 本视频−别的视频':('own','other'),'对照 别的视频−平均段':('other','mean'),'参照 只放大本视频读':('own','none'),'参照 只放大别的视频读':('other','none')}
pr,cl=p1.task2(R,'验证 2K 保留，四种循环顺序平均后的分数',V)
p1.pair(pr,cl,'F2 本视频−平均段','对照 别的视频−平均段','换序平均后 本视频版 vs 对照')
p1.pair(pr,cl,'参照 只放大本视频读','参照 只放大别的视频读','换序平均后 读本视频 vs 读别的视频（都按 λ 选）')

