
from cm import *
VS=np.array([VAL['q'][q]['stream'] for q in VQ]); LV=np.array([LVB['q'][q]['video'] for q in LQ])
G=lambda q: VAL['q'][q]['gt']
def L(q,k): return np.asarray(VAL['q'][q]['lg112'][k],float)
# cyclic-order mapping check: find shift so that unrotated none@o1 best matches none
def unrot(x,k,sign):
    n=len(x); return np.array([x[(j+sign*k)%n] for j in range(n)])
for sign in (1,-1):
    ag=np.mean([np.argmax(unrot(L(q,'none@o1_2048'),1,sign))==np.argmax(L(q,'none_2048')) for q in VQ])
    print('sign',sign,'none@o1 unrot argmax agreement with none',round(ag,3))
SIGN=max((1,-1),key=lambda sg: np.mean([np.argmax(unrot(L(q,'none@o1_2048'),1,sg))==np.argmax(L(q,'none_2048')) for q in VQ]))
def avg4(q,rd):
    xs=[L(q,f'{rd}_2048')]+[unrot(L(q,f'{rd}@o{k}_2048'),k,SIGN) for k in (1,2,3) if f'{rd}@o{k}_2048' in VAL['q'][q]['lg112']]
    return np.mean(xs,0)
def count(fn,Q=VQ,gtf=G): return np.array([right(fn(q),gtf(q)) for q in Q])
print('r112 2K counts none/own/other/mean/bdd:',[count(lambda q,k=k: L(q,k+'_2048')).sum() for k in ('none','own','other','mean','bdd')])
print('r112 4-order avg none/own/other/mean:',[count(lambda q,k=k: avg4(q,k)).sum() for k in ('none','own','other','mean')])
LAMS=[0,0.25,0.5,1,2,4,8]
print('\n| 版本 | λ='+' | '.join(map(str,LAMS))+' |')
for nm,fn in [('不读+λ(本视频−平均段)',lambda q,l: L(q,'none_2048')+l*(L(q,'own_2048')-L(q,'mean_2048'))),
              ('对照: 不读+λ(别的视频B−平均段)',lambda q,l: L(q,'none_2048')+l*(L(q,'bdd_2048')-L(q,'mean_2048'))),
              ('不读+λ(本视频−别的视频)',lambda q,l: L(q,'none_2048')+l*(L(q,'own_2048')-L(q,'other_2048'))),
              ('对照: 不读+λ(别的视频B−别的视频)',lambda q,l: L(q,'none_2048')+l*(L(q,'bdd_2048')-L(q,'other_2048'))),
              ('换序平均 不读+λ(本视频−平均段)',lambda q,l: avg4(q,'none')+l*(avg4(q,'own')-avg4(q,'mean'))),
              ('换序平均 对照 不读+λ(别的视频−平均段)',lambda q,l: avg4(q,'none')+l*(avg4(q,'other')-avg4(q,'mean'))),
              ('最简: 不读+λ(本视频−不读)',lambda q,l: L(q,'none_2048')+l*(L(q,'own_2048')-L(q,'none_2048')))]:
    print('| '+nm+' | '+' | '.join(str(count(lambda q: fn(q,l)).sum()) for l in LAMS)+' |')
# paired CIs at lam=1 and best lam
for l in (1,2,4):
    a=count(lambda q: L(q,'none_2048')+l*(L(q,'own_2048')-L(q,'mean_2048'))); b=count(lambda q: L(q,'none_2048')+l*(L(q,'bdd_2048')-L(q,'mean_2048'))); n0=count(lambda q: L(q,'none_2048'))
    v34=[VQ.index(q) for q in VAL34]
    print(f'val λ={l}: 差分(本)−差分(别B) {fmt(boot(a-b,VS))}; 差分(本)−不读 {fmt(boot(a-n0,VS))}; VAL34: 差分本 {a[v34].sum()} 差分别B {b[v34].sum()} 不读 {n0[v34].sum()}')
# content term size: share of variance of (own-none) explained by (mean-none), per option centered
def cen(x): return x-x.mean()
num=sum(((cen(L(q,'own_2048')-L(q,'mean_2048')))**2).sum() for q in VQ); den=sum(((cen(L(q,'own_2048')-L(q,'none_2048')))**2).sum() for q in VQ)
print('val: |本视频−平均段|^2 / |本视频−不读|^2 (centered) =',round(num/den,3))
# LVB: only other as reference
LG=lambda q,k: np.asarray(LVB['q'][q]['lg'][k],float); GL=lambda q: LVB['q'][q]['gt']
print('\nLVB λ: '+' '.join(f'{l}:{count(lambda q: LG(q,"carved_none")+l*(LG(q,"own")-LG(q,"other")),LQ,GL).sum()}' for l in LAMS))
n0=count(lambda q: LG(q,'carved_none'),LQ,GL)
for l in (0.5,1,2):
    a=count(lambda q: LG(q,'carved_none')+l*(LG(q,'own')-LG(q,'other')),LQ,GL)
    k43=[LQ.index(q) for q in KEY43]; k54=[LQ.index(q) for q in LVBNOREAD54]
    print(f'LVB λ={l}: 差分−不读 {fmt(boot(a-n0,LV))}; KEY43 {a[k43].sum()} (不读 {n0[k43].sum()}); 54题 {a[k54].sum()} (不读 {n0[k54].sum()})')
# letter-debiased none LOVO (simplest calibration)
def cenl(x): return x-x.mean()
off={}
deb=[]
for q in LQ:
    v=LVB['q'][q]['video']; others=[p for p in LQ if LVB['q'][p]['video']!=v]
deb_off={}
vids=sorted(set(LV))
for v in vids:
    deb_off[v]=np.mean([cenl(LG(p,'carved_none')) for p in LQ if LVB['q'][p]['video']!=v],0)
nd=count(lambda q: LG(q,'carved_none')-deb_off[LVB['q'][q]['video']],LQ,GL)
print('LVB 不读去字母偏好(留一视频) =',nd.sum(), ' vs 不读',n0.sum())
for l in (0.5,1,2):
    a=count(lambda q: LG(q,'carved_none')-deb_off[LVB['q'][q]['video']]+l*(LG(q,'own')-LG(q,'other')),LQ,GL)
    print(f'LVB 去偏不读+λ(本−别) λ={l}: {a.sum()}  vs 去偏不读 {fmt(boot(a-nd,LV))}')

