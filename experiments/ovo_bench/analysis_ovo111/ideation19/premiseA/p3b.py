
from p3 import *
rng=np.random.default_rng(0)
def perq_lv(f):
    Ws={v:f(LV['W'][v])[0] for v in LV['W']}; out=[]
    for q in LV['Q']:
        v=q['video']; u=LV['other'][v]; n=len(Ws[v]); Wx=Ws[u][np.arange(n)%len(Ws[u])]; g=q['gt']; O=q['O']
        Go=groups(v,Ws[v]); Gx=groups(v,Wx)
        out.append([top1(nrm(Ws[v][q['h30']])@nrm(O).T,g), top1(nrm(Wx[q['h30']])@nrm(O).T,g), top1(nrm(Go[q['hit']])@nrm(O).T,g), top1(nrm(Gx[q['hit']])@nrm(O).T,g), top1(nrm(Go)@nrm(O).T,g)])
    return np.array(out)
cl=np.array([q['video'] for q in LV['Q']]); ucl=np.unique(cl); idx=rng.integers(0,len(ucl),(2000,len(ucl)))
def cb(v):
    s=np.array([v[cl==c].sum() for c in ucl]); b=s[idx].sum(1); return f'{v.sum():+d} [{np.percentile(b,2.5):+.0f},{np.percentile(b,97.5):+.0f}]'
A=perq_lv(t_raw)
P('| 空间 | 30 秒证据段排第一 比原始 | 合并证据组排第一 比原始 | 所有组取最大 比原始 | (本视频−别的视频) 30 秒段 比原始 | (本视频−别的视频) 合并组 比原始 |'); P('|---|---|---|---|---|---|')
for k in ('(b1) 减本流在线均值（只用之前的段）','(b2) 减本流全部段均值（答题时）','(c1) 在线对角白化','(c2) 收缩白化（答题时，段一侧）'):
    X=perq_lv(TR[k]); d=X-A
    P(f'| {k} | {cb(d[:,0])} | {cb(d[:,2])} | {cb(d[:,4])} | {cb(d[:,0]-d[:,1])} | {cb(d[:,2]-d[:,3])} |')

