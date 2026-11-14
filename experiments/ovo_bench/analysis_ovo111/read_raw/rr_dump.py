
import json, glob, numpy as np, pandas as pd
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=f'{B}/analysis_ovo111/read_raw'
exec(open(f'{OD}/rr_extract.py').read().split('rows=[]')[0])
V=pd.read_csv(f'{OD}/val150_perq_aug.csv'); L=pd.read_csv(f'{OD}/lvb_perq_aug.csv')
# option-level WeMM order for val
OPT={}
for f in sorted(glob.glob(f'{B}/results/r111/train/val_step150/*.jsonl')):
    LL=[json.loads(l) for l in open(f)]; st=[r for r in LL if r['kind']=='stream'][0]; s=BYV[st['target']]
    Wo=nrm(W_of(s)); Wx=nrm(by_prop(W_of(BYV[s['partner']]),s['nT']))
    for q in [r for r in LL if r['kind']=='q']:
        O,_=opts_vec(q['stem'],q['id']); OPT[q['id']]=((Wo@O.T)[q['ev_segs']].max(0),(Wx@O.T)[q['ev_segs']].max(0))
L2=lambda i:'ABCDEFG'[i]
def fmt_val(r,k):
    co,cx=OPT[r.id]; ops=r.options.split(' | ')
    o=' / '.join(('*' if i==r['gt'] else '')+L2(i)+'.'+op[:48] for i,op in enumerate(ops))
    return (f"- {r.id} [{r.t2}{' 整段' if r.whole else ''}; 距证据{r.dist}s; 证据段{r.nev}个/共{r.nT}] Q: {r.question[:120]}\n    {o}\n"
            f"    WeMM证据段排序(本视频): {''.join(L2(i) for i in np.argsort(-co))} (正确第一={r.own_ev_top1}, 证据段在正确选项最像段名次 {r.ev_rank_gt}); 别的视频同槽位排序 {''.join(L2(i) for i in np.argsort(-cx))}\n"
            f"    margin 不读 {r[k+'_none_m']:+.2f} 本视频 {r[k+'_own_m']:+.2f} 别的视频 {r[k+'_other_m']:+.2f} | 诊断作业: 本视频 {r['d'+k+'_own_m']:+.2f} 平均段 {r['d'+k+'_mean_m']:+.2f} 空输入 {r['d'+k+'_zero_m']:+.2f} | 只给问题对={r.qonly} 预测 不读{L2(r[k+'_none_pred'])} 本{L2(r[k+'_own_pred'])} 别{L2(r[k+'_other_pred'])}")
out=[]
for k in ('keep2','del2'):
    n,o,x=V[k+'_none'],V[k+'_own'],V[k+'_other']
    cl=[('A 不读错、本视频对、别的视频错',(n==0)&(o==1)&(x==0)),('B 不读错、本视频对、别的视频也对',(n==0)&(o==1)&(x==1)),('C 不读对、本视频错',(n==1)&(o==0)),('D 本视频错、别的视频对',(o==0)&(x==1)),('E 不读对、本视频对、别的视频错',(n==1)&(o==1)&(x==0))]
    for nm,m in cl:
        d=V[m]; out.append(f"\n### 验证 {k} 类 {nm}（{len(d)} 题）")
        for _,r in d.iterrows(): out.append(fmt_val(r,k))
open(f'{OD}/rr_dump_val.txt','w').write('\n'.join(out))
# LVBench
def fmt_l(r):
    ops=r.options.split(' | '); o=' / '.join(('*' if i==r['gt'] else '')+L2(i)+'.'+op[:48] for i,op in enumerate(ops))
    return (f"- {r.id} {r.video} [{r.task}; 证据 {r.ev_a}-{r.ev_b}s / {r.dur:.0f}s; 证据组{r.nev}个, 平均{r.ev_grp_size}段] Q: {r.question[:130]}\n    {o}\n"
            f"    WeMM 证据组正确第一 本视频={r.own_ev_top1} 别的视频={r.oth_ev_top1}; 所有组取最大={r.own_all_top1}; 30秒段={r.own30_ev_top1}; 证据组名次 {r.ev_rank_gt}\n"
            f"    margin 只给问题 {r.qonly_m:+.2f} 不读 {r.carved_none_m:+.2f} 本视频 {r.own_m:+.2f} 别的 {r.other_m:+.2f} | 遮掉细节库 不读 {r.masked_none_m:+.2f} 本 {r.masked_own_m:+.2f} 别 {r.masked_other_m:+.2f} | 预测 不读{L2(r.carved_none_pred)} 本{L2(r.own_pred)} 别{L2(r.other_pred)}")
n,o,x=L.carved_none,L.own,L.other; out=[]
for nm,m,cap in [('A 本视频对、别的视频错',(o==1)&(x==0),99),('D 本视频错、别的视频对',(o==0)&(x==1),99),('B 不读错、本视频对、别的视频也对',(n==0)&(o==1)&(x==1),14),('C 不读对、本视频错',(n==1)&(o==0),14)]:
    d=L[m]; out.append(f"\n### LVBench 类 {nm}（{len(d)} 题，列出前 {min(cap,len(d))} 题，按视频与题号排序）")
    for _,r in d.head(cap).iterrows(): out.append(fmt_l(r))
open(f'{OD}/rr_dump_lvb.txt','w').write('\n'.join(out))
# letter analysis
res=[]
for nm,df,nc,oc,xc in (('LVBench',L,'carved_none','own','other'),('验证2K不删',V,'keep2_none','keep2_own','keep2_other'),('验证8K不删',V,'keep8_none','keep8_own','keep8_other')):
    res.append(nm+' 按正确字母：'+'；'.join(f"{L2(g)} n={len(d)} 不读{d[nc].sum()} 本视频{d[oc].sum()} 别的{d[xc].sum()}" for g,d in df.groupby('gt')))
print('\n'.join(res)); open(f'{OD}/rr_letter.md','w').write('\n'.join(res))

