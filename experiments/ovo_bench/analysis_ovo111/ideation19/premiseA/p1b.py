
import p1
from p1 import *
def design2(R,target):
    X={'F':[],'P':[],'C':[]}; y=[]; cl=[]
    for r in R:
        F=fmt_feats(r['opts']); n=len(r['opts'])
        dn=zc(r['lg']['own']-r['lg']['none']); dx=zc(r['lg']['other']-r['lg']['none'])
        evo=r['Co'][r['ev']].max(0); allo=r['Co'].max(0); evx=r['Cx'][r['ev']].max(0); allx=r['Cx'].max(0)
        yy={'other|C本视频':dx,'other|C别的视频':dx,'own|C别的视频':dn}[target]
        C=np.stack([zc(evo),zc(allo)],1) if target=='other|C本视频' else np.stack([zc(evx),zc(allx)],1)
        X['F'].append(F); X['P'].append(zc(r['lg']['none'])[:,None]); X['C'].append(C); y.append(yy); cl+=[r['cl']]*n
    return {k:np.concatenate(v) for k,v in X.items()}, np.concatenate(y), np.array(cl)
p1.design=design2
def energy(R,name):
    a=sum(float((zc(r['lg']['own']-r['lg']['none'])**2).sum()) for r in R); b=sum(float((zc(r['lg']['own']-r['lg']['other'])**2).sum()) for r in R)
    P(f'- {name}：Δz_本视频−Δz_别的视频 的平方和 / Δz_本视频 的平方和 = {b/a:.3f}')
for nm,R in (('验证 2K 保留',val_recs('2048','')),('验证 2K 删证据',val_recs('2048','del_')),('LVBench',lv_recs())):
    energy(R,nm)
    for t in ('other|C本视频','other|C别的视频','own|C别的视频'):
        p1.task1.__globals__['design']=design2
        X,y,cl=design2(R,t)
        # reuse task1 internals by temporarily overriding target
        import types
    for t in ('other|C本视频','other|C别的视频','own|C别的视频'):
        def d(R,target,t=t): return design2(R,t)
        p1.task1.__globals__['design']=d
        p1.task1(R,nm+' '+t)

