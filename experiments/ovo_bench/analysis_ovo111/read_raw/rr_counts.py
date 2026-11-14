
import pandas as pd, numpy as np
OD='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/read_raw'
V=pd.read_csv(f'{OD}/val150_perq_aug.csv'); L=pd.read_csv(f'{OD}/lvb_perq_aug.csv')
out=[]; P=out.append
P(f"验证 250 条记录中不同题目 {V.id.nunique()}，不同被问视频 {V.stem.nunique()}；出现次数分布 {V.id.value_counts().value_counts().sort_index().to_dict()}")
for k in ('keep2','del2','keep8','del8'):
    n,o,x=V[k+'_none'],V[k+'_own'],V[k+'_other']
    for nm,m in (('不读错本对别错',(n==0)&(o==1)&(x==0)),('不读错本对别对',(n==0)&(o==1)&(x==1)),('不读对本错',(n==1)&(o==0)),('本错别对',(o==0)&(x==1)),('难题本对别错',V[k+'_hard']&(o==1)&(x==0)),('难题本错别对',V[k+'_hard']&(o==0)&(x==1))):
        d=V[m]
        P(f"{k} {nm}: 记录 {len(d)} 不同题 {d.id.nunique()} | 不读预测A {int((d[k+'_none_pred']==0).sum())} 正确答案A {int((d['gt']==0).sum())} | 别的视频读后与不读同字母 {int((d[k+'_other_pred']==d[k+'_none_pred']).sum())} | 平均段答对 {int(d['d'+k+'_mean'].sum())} | 是否非目标视频(填充视频) {int((d.is_target==0).sum())} | 距证据>600s {int((d.dist>600).sum())}")
    hd=V[V[k+'_hard']]; P(f"{k} 难题 记录 {len(hd)} 不同题 {hd.id.nunique()}；难题中本视频−别的视频 按不同题去重（同题取平均）: {hd.groupby('id')[k+'_dox'].mean().sum():+.2f}")
# question type share: existence
for k in ('keep2','keep8'):
    ex=V[V.t2=='object/object-existence']; P(f"{k} 存在类 n={len(ex)}：不读 {ex[k+'_none'].sum()} 本 {ex[k+'_own'].sum()} 别 {ex[k+'_other'].sum()}；不读预测含 'No' 的选项 {sum(('No' in ex.options.iloc[i].split(' | ')[ex[k+'_none_pred'].iloc[i]][:3]) for i in range(len(ex)))}，本视频 {sum(('No' in ex.options.iloc[i].split(' | ')[ex[k+'_own_pred'].iloc[i]][:3]) for i in range(len(ex)))}，别的视频 {sum(('No' in ex.options.iloc[i].split(' | ')[ex[k+'_other_pred'].iloc[i]][:3]) for i in range(len(ex)))}，正确为 No {sum(('No' in ex.options.iloc[i].split(' | ')[ex['gt'].iloc[i]][:3]) for i in range(len(ex)))}")
# LVBench classes
n,o,x=L.carved_none,L.own,L.other
for nm,m in (('本对别错',(o==1)&(x==0)),('本错别对',(o==0)&(x==1)),('不读错本对别对',(n==0)&(o==1)&(x==1)),('不读对本错',(n==1)&(o==0))):
    d=L[m]; P(f"LVBench {nm}: {len(d)} | 不读预测A {int((d.carved_none_pred==0).sum())} 本视频预测C/D {int((d.own_pred>=2).sum())} 正确C/D {int((d['gt']>=2).sum())} | WeMM证据组对 {int(d.own_ev_top1.sum())} 别的视频 {int(d.oth_ev_top1.sum())} | 所有组取最大对 {int(d.own_all_top1.sum())} | 不同视频 {d.video.nunique()}")
a=L[(o==1)&(x==0)].own_ev_top1; b=L[(o==0)&(x==1)].own_ev_top1
import math
from scipy.stats import fisher_exact
P(f"LVBench 本对别错 vs 本错别对 的 WeMM 证据组排第一: {a.sum()}/{len(a)} vs {b.sum()}/{len(b)}，Fisher 双侧 p={fisher_exact([[a.sum(),len(a)-a.sum()],[b.sum(),len(b)-b.sum()]])[1]:.3f}")
a=L[(L.masked_own==1)&(L.masked_other==0)].own_ev_top1; b=L[(L.masked_own==0)&(L.masked_other==1)].own_ev_top1
P(f"LVBench 遮掉细节库 本对别错 vs 本错别对 的 WeMM 证据组排第一: {a.sum()}/{len(a)} vs {b.sum()}/{len(b)}，Fisher p={fisher_exact([[a.sum(),len(a)-a.sum()],[b.sum(),len(b)-b.sum()]])[1]:.3f}")
# ovo-107 letter
if 'r107_own' in L: 
    pass
print('\n'.join(out)); open(f'{OD}/rr_counts.md','w').write('\n'.join(out))

