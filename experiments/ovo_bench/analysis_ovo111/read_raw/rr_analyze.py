
import pandas as pd, numpy as np, collections
OD='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/read_raw'
V=pd.read_csv(f'{OD}/val150_perq.csv'); L=pd.read_csv(f'{OD}/lvb_perq.csv')
V['t2']=V.type.str.split('/').str[:2].str.join('/')
out=[]; P=out.append
rng=np.random.default_rng(0)
def boot(df,col,unit,n=5000):
    g=df.groupby(unit)[col].sum(); vals=g.values; k=len(vals)
    s=[vals[rng.integers(0,k,k)].sum() for _ in range(n)]; return f"{vals.sum():+.0f} [{np.percentile(s,2.5):+.0f}, {np.percentile(s,97.5):+.0f}]"
def bootm(df,col,unit,n=5000):
    g=df.groupby(unit)[col].agg(['sum','count']); k=len(g)
    s=[]
    for _ in range(n):
        i=rng.integers(0,k,k); s.append(g['sum'].values[i].sum()/g['count'].values[i].sum())
    return f"{df[col].mean():+.3f} [{np.percentile(s,2.5):+.3f}, {np.percentile(s,97.5):+.3f}]"
P('# 读原文角度：程序汇总（rr_analyze.py 输出）\n')
P(f"验证 250 题：证据段把正确选项排第一 本视频 {V.own_ev_top1.sum()} / 别的视频（同槽位）{V.oth_ev_top1.sum()}；所有段取最大 本视频 {V.own_all_top1.sum()}（筛题规则保证）/ 别的视频 {V.oth_all_top1.sum()}；证据段是正确选项最像的段（名次 1）{(V.ev_rank_gt==1).sum()}；问题文字最像的段是证据段 {(V.ev_rank_q==1).sum()}")
P(f"LVBench 314 题（ovo-111 实际的合并组，别的视频 = 列表里下一个视频）：证据组排第一 本视频 {L.own_ev_top1.sum()} / 别的视频 {L.oth_ev_top1.sum()}；所有组取最大 {L.own_all_top1.sum()} / {L.oth_all_top1.sum()}；证据组是正确选项最像的组 {(L.ev_rank_gt==1).sum()}\n")
for k,lab in (('keep2','2K 不删'),('del2','2K 删证据段'),('keep8','8K 不删'),('del8','8K 删证据段')):
    n,o,x=V[f'{k}_none'],V[f'{k}_own'],V[f'{k}_other']; dm=V[f'd{k}_mean']; do=V[f'd{k}_own']
    V[f'{k}_dox']=o-x; V[f'{k}_dmx']=V[f'{k}_own_m']-V[f'{k}_other_m']; V[f'{k}_hard']=(V.qonly==0)&(n==0)
    V[f'{k}_domean']=do-dm; V[f'{k}_dmmean']=V[f'd{k}_own_m']-V[f'd{k}_mean_m']
    cls={'不读错、本视频对、别的视频也对':(n==0)&(o==1)&(x==1),'不读错、本视频对、别的视频错':(n==0)&(o==1)&(x==0),'不读错、本视频错、别的视频对':(n==0)&(o==0)&(x==1),
         '不读对、本视频错':(n==1)&(o==0),'本视频对、别的视频错（不论不读）':(o==1)&(x==0),'本视频错、别的视频对（不论不读）':(o==0)&(x==1),'全部':n>-1}
    P(f'\n## 验证 第150步 {lab}\n')
    P('| 类别 | 题数 | 证据段排第一·本视频 | 同槽位·别的视频 | 证据段为最像段 | 不读时正确字母 margin 中位数 | 本视频−别的视频 margin 均值 | 整段概括题占比 | 被问视频是目标视频占比 | 提问距证据秒数中位数 | 平均段答对 | 难题数 |')
    P('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for c,m in cls.items():
        d=V[m]
        if len(d)==0: P(f'| {c} | 0 |'); continue
        P(f"| {c} | {len(d)} | {d.own_ev_top1.mean():.2f} | {d.oth_ev_top1.mean():.2f} | {(d.ev_rank_gt==1).mean():.2f} | {d[f'{k}_none_m'].median():+.2f} | {d[f'{k}_dmx'].mean():+.3f} | {d.whole.mean():.2f} | {d.is_target.mean():.2f} | {d.dist.median():.0f} | {d[f'd{k}_mean'].mean():.2f} | {int(d[f'{k}_hard'].sum())} |")
    P(f'\n本视频 − 别的视频（题数差 [95% 按流自助]；正确字母 margin 差均值 [95%]），按 WeMM 证据段是否把正确选项排第一分开：\n')
    P('| 子集 | 题数 | 本视频−别的视频 题数 | margin 差 | 本视频−平均段 题数（诊断作业） | margin 差（本视频−平均段） |'); P('|---|---|---|---|---|---|')
    for sub,m in (('全部',V.qonly>-1),('WeMM 证据段排第一',V.own_ev_top1==1),('WeMM 证据段没排第一',V.own_ev_top1==0),('本视频排第一且别的视频不排第一',(V.own_ev_top1==1)&(V.oth_ev_top1==0)),
                  ('难题',V[f'{k}_hard']),('难题 且 WeMM 排第一',V[f'{k}_hard']&(V.own_ev_top1==1)),('难题 且 WeMM 没排第一',V[f'{k}_hard']&(V.own_ev_top1==0)),
                  ('整段概括题',V.whole==1),('非整段题',V.whole==0),('难题·整段概括题',V[f'{k}_hard']&(V.whole==1)),('难题·非整段题',V[f'{k}_hard']&(V.whole==0))):
        d=V[m]; P(f"| {sub} | {len(d)} | {boot(d,f'{k}_dox','stream')} | {bootm(d,f'{k}_dmx','stream')} | {boot(d,f'{k}_domean','stream')} | {bootm(d,f'{k}_dmmean','stream')} |")
    hd=V[V[f'{k}_hard']]
    P(f"\n难题题型（前两级）：本视频−别的视频 按题型：" + '；'.join(f"{t} n={len(g)} 差{g[f'{k}_dox'].sum():+d}" for t,g in hd.groupby('t2')))
    P("全部题题型：" + '；'.join(f"{t} n={len(g)} 差{g[f'{k}_dox'].sum():+d} 本视频−不读{(g[f'{k}_own']-g[f'{k}_none']).sum():+d}" for t,g in V.groupby('t2')))
    P("提问距证据（秒）三分位：" + '；'.join(f"{iv} n={len(g)} 差{g[f'{k}_dox'].sum():+d} 本视频−不读{(g[f'{k}_own']-g[f'{k}_none']).sum():+d}" for iv,g in V.groupby(pd.qcut(V.dist,3),observed=True)))
    P("不读时 margin 分段（本视频−不读 / 别的视频−不读 / 本视频−别的视频）：" + '；'.join(f"{iv} n={len(g)} {(g[f'{k}_own']-g[f'{k}_none']).sum():+d}/{(g[f'{k}_other']-g[f'{k}_none']).sum():+d}/{g[f'{k}_dox'].sum():+d}" for iv,g in V.groupby(pd.cut(V[f'{k}_none_m'],[-99,-2,-0.5,0,0.5,2,99]),observed=True)))
    pc=lambda col: [int((V[col]==i).sum()) for i in range(4)]
    P(f"预测字母分布 A-D：不读 {pc(f'{k}_none_pred')} 本视频 {pc(f'{k}_own_pred')} 别的视频 {pc(f'{k}_other_pred')}；正确答案 {[int((V['gt']==i).sum()) for i in range(4)]}")
# LVBench
n,o,x=L.carved_none,L.own,L.other; L['dox']=o-x; L['dmx']=L.own_m-L.other_m; L['hard']=(L.qonly==0)&(n==0)
L['mdox']=L.masked_own-L.masked_other; L['mdmx']=L.masked_own_m-L.masked_other_m
cls={'不读错、本视频对、别的视频也对':(n==0)&(o==1)&(x==1),'不读错、本视频对、别的视频错':(n==0)&(o==1)&(x==0),'不读错、本视频错、别的视频对':(n==0)&(o==0)&(x==1),
     '不读对、本视频错':(n==1)&(o==0),'本视频对、别的视频错（不论不读）':(o==1)&(x==0),'本视频错、别的视频对（不论不读）':(o==0)&(x==1),'全部':n>-1}
P('\n## LVBench 314 题（第150步，细节库在，片段区满且合并）\n')
P('| 类别 | 题数 | 证据组排第一·本视频 | 同槽位·别的视频 | 30秒段证据排第一·本视频 | 证据组为最像组 | 不读 margin 中位数 | 本视频−别的视频 margin 均值 | 证据位置（占视频比例）中位数 | 证据组平均段数 |')
P('|---|---|---|---|---|---|---|---|---|---|')
for c,m in cls.items():
    d=L[m]; P(f"| {c} | {len(d)} | {d.own_ev_top1.mean():.2f} | {d.oth_ev_top1.mean():.2f} | {d.own30_ev_top1.mean():.2f} | {(d.ev_rank_gt==1).mean():.2f} | {d.carved_none_m.median():+.2f} | {d.dmx.mean():+.3f} | {d.evpos.median():.2f} | {d.ev_grp_size.mean():.2f} |")
P('\n| 子集 | 题数 | 本视频−别的视频 题数 [95% 按视频] | margin 差 | 遮掉细节库：本视频−别的视频 | margin 差（遮掉细节库） |'); P('|---|---|---|---|---|---|')
for sub,m in (('全部',L['gt']>-1),('WeMM 证据组排第一',L.own_ev_top1==1),('WeMM 证据组没排第一',L.own_ev_top1==0),('本视频排第一且别的视频不排第一',(L.own_ev_top1==1)&(L.oth_ev_top1==0)),
              ('所有组取最大排第一',L.own_all_top1==1),('所有组取最大没排第一',L.own_all_top1==0),('难题',L.hard),('难题且 WeMM 排第一',L.hard&(L.own_ev_top1==1)),('证据组只有 1 段',L.ev_grp_size<=1),('证据组平均多于 1 段',L.ev_grp_size>1)):
    d=L[m]; P(f"| {sub} | {len(d)} | {boot(d,'dox','video')} | {bootm(d,'dmx','video')} | {boot(d,'mdox','video')} | {bootm(d,'mdmx','video')} |")
P("\n按题型：" + '；'.join(f"{t} n={len(g)} 本视频−别的视频{g.dox.sum():+d} 本视频−不读{(g.own-g.carved_none).sum():+d} WeMM排第一{g.own_ev_top1.mean():.2f}" for t,g in L.groupby('task')))
P("证据位置三分位：" + '；'.join(f"{iv} n={len(g)} 本视频−别的视频{g.dox.sum():+d} 本视频−不读{(g.own-g.carved_none).sum():+d}" for iv,g in L.groupby(pd.qcut(L.evpos,3),observed=True)))
P("不读 margin 分段（本视频−不读 / 别的视频−不读 / 本视频−别的视频）：" + '；'.join(f"{iv} n={len(g)} {(g.own-g.carved_none).sum():+d}/{(g.other-g.carved_none).sum():+d}/{g.dox.sum():+d}" for iv,g in L.groupby(pd.cut(L.carved_none_m,[-99,-2,-0.5,0,0.5,2,99]),observed=True)))
pc=lambda col: [int((L[col]==i).sum()) for i in range(4)]
P(f"预测字母分布 A-D：不读 {pc('carved_none_pred')} 本视频 {pc('own_pred')} 别的视频 {pc('other_pred')} 遮掉细节库不读 {pc('masked_none_pred')} 遮掉读本视频 {pc('masked_own_pred')}；正确答案 {[int((L['gt']==i).sum()) for i in range(4)]}")
# ovo-107 vs 111 on same questions
if 'r107_own' in L:
    P(f"ovo-107 与 ovo-111 读本视频逐题一致 {(L.r107_own==L.own).sum()}/314；ovo-107 本视频对而 111 错 {((L.r107_own==1)&(L.own==0)).sum()}，相反 {((L.r107_own==0)&(L.own==1)).sum()}；ovo-107 本视频对、111 错的题 WeMM 证据组排第一 {L[(L.r107_own==1)&(L.own==0)].own_ev_top1.mean():.2f}")
open(f'{OD}/rr_summary.md','w').write('\n'.join(out)); V.to_csv(f'{OD}/val150_perq_aug.csv',index=False); L.to_csv(f'{OD}/lvb_perq_aug.csv',index=False)
print('ok', len(out))

