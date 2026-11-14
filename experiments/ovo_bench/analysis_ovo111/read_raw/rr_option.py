
import json, glob, numpy as np, pandas as pd, csv
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=f'{B}/analysis_ovo111/read_raw'
exec(open(f'{OD}/rr_extract.py').read().split('rows=[]')[0])   # helpers
rng=np.random.default_rng(1); out=[]; P=out.append
def cen(a): return a-a.mean(-1,keepdims=True)
recs=[]  # per question: unit, dict of centered vectors
for f in sorted(glob.glob(f'{B}/results/r111/train/val_step150/*.jsonl')):
    L=[json.loads(l) for l in open(f)]; st=[r for r in L if r['kind']=='stream'][0]; s=BYV[st['target']]
    Wo=nrm(W_of(s)); Wx=nrm(by_prop(W_of(BYV[s['partner']]),s['nT']))
    D={r['id']:r for r in map(json.loads,open(f.replace('val_step150','diag_step150'))) if r['kind']=='q'}
    for q in [r for r in L if r['kind']=='q']:
        O,_=opts_vec(q['stem'],q['id']); Co=Wo@O.T; Cx=Wx@O.T; ev=q['ev_segs']
        m=dict(unit=s['target'],gt=q['gt'],co_ev=cen(Co[ev].max(0)),cx_ev=cen(Cx[ev].max(0)),co_max=cen(Co.max(0)),cx_max=cen(Cx.max(0)),co_mean=cen(Co.mean(0)),cx_mean=cen(Cx.mean(0)),
               cm_ev=cen((nrm(Wo.mean(0,keepdims=True))@O.T)[0]))
        for b in ('2048','8192'):
            for c,p in (('keep',''),('del','del_')):
                k=f'{c}{b[0]}'; lg=lambda r: np.array(q['lg'][f'{p}{r}_{b}'])
                m[k+'_ox']=cen(lg('own')-lg('other')); m[k+'_on']=cen(lg('own')-lg('none')); m[k+'_xn']=cen(lg('other')-lg('none'))
                dl=lambda r: np.array(D[q['id']]['lg'][f'{p}{r}_{b}']); m[k+'_om']=cen(dl('own')-dl('mean')); m[k+'_mn']=cen(dl('mean')-dl('none'))
        m['gt']=q['gt']; recs.append(m)
def corr(recs,y,x,unit='unit',n=2000):
    Y=np.concatenate([r[y] for r in recs]); X=np.concatenate([r[x] for r in recs]); c=np.corrcoef(X,Y)[0,1]
    us=sorted(set(r[unit] for r in recs)); by={u:[r for r in recs if r[unit]==u] for u in us}; bs=[]
    for _ in range(n):
        rr=[r for u in rng.choice(us,len(us)) for r in by[u]]; bs.append(np.corrcoef(np.concatenate([r[x] for r in rr]),np.concatenate([r[y] for r in rr]))[0,1])
    return f"{c:+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]"
def top(recs,y,x):  # share of questions where the option with largest logit change is the WeMM argmax option
    return f"{np.mean([np.argmax(r[y])==np.argmax(r[x]) for r in recs]):.3f}"
P('# 选项层检验：读片段带来的字母分数变化是否跟着 WeMM 余弦走（每题 4 个选项都先减去本题均值，再把所有题合起来算相关；95% 按流/视频自助 2000 次）\n')
P('## 验证 第150步（20 条流，250 题，1000 个选项）\n')
P('| 情况 | y = 本视频−别的视频 的字母分数变化 vs (本视频证据段余弦−别的视频同槽位余弦) | vs 本视频所有段取最大−别的视频所有段取最大 | vs 本视频所有段平均−别的视频所有段平均 | 本视频−别的视频变化最大的选项 = WeMM（证据段，差值）第一的选项 比例 |')
P('|---|---|---|---|---|')
for r in recs: r['d_ev']=r['co_ev']-r['cx_ev']; r['d_max']=r['co_max']-r['cx_max']; r['d_mean']=r['co_mean']-r['cx_mean']
for k in ('keep2','del2','keep8','del8'):
    P(f"| {k} | {corr(recs,k+'_ox','d_ev')} | {corr(recs,k+'_ox','d_max')} | {corr(recs,k+'_ox','d_mean')} | {top(recs,k+'_ox','d_ev')} |")
P('\n| 情况 | 本视频−不读 vs 本视频证据段余弦 | 本视频−不读 vs 本视频所有段平均余弦 | 别的视频−不读 vs 别的视频所有段平均余弦 | 本视频−平均段（诊断） vs 本视频证据段余弦 | 平均段−不读（诊断） vs 本视频所有段平均余弦 |')
P('|---|---|---|---|---|---|')
for k in ('keep2','del2','keep8','del8'):
    P(f"| {k} | {corr(recs,k+'_on','co_ev')} | {corr(recs,k+'_on','co_mean')} | {corr(recs,k+'_xn','cx_mean')} | {corr(recs,k+'_om','co_ev')} | {corr(recs,k+'_mn','co_mean')} |")
# letter prior: logit change by option position, mean over questions
P('\n各字母位置上的平均分数变化（未中心化前不比较；这里用中心化后按选项位置 A-D 平均，说明与内容无关的字母偏移）：')
for k in ('keep2','keep8'):
    for y in ('_on','_xn'):
        P(f"- {k}{y}: " + ' '.join(f"{v:+.3f}" for v in np.mean([r[k+y] for r in recs if len(r[k+y])==4],0)))
# LVBench
QA={x['id']:x for x in map(json.loads,open(f'{B}/data/lvb_full_stream.jsonl'))}; VALL=json.load(open(f'{B}/data/qsel51.json'))['videos']; TL=f'{B}/results/r101/r83v/v'; lr=[]; LQ=[]
for v in VALL:
    z=np.load(f'{TL}/{v}.npz'); T=z['tiles']; nT=len(T); u=VALL[(VALL.index(v)+1)%len(VALL)]; zu=np.load(f'{TL}/{u}.npz')
    Wo=z['tile'].astype(np.float32); Wx=zu['tile'].astype(np.float32)[np.arange(nT)%len(zu['tile'])]
    A=np.load(f'{B}/results/r111/lvb/{v}.att.npz'); gf,gl=A['groups_first'],A['groups_last']
    Go=nrm(np.stack([Wo[a:b+1].mean(0) for a,b in zip(gf,gl)])); Gx=nrm(np.stack([Wx[a:b+1].mean(0) for a,b in zip(gf,gl)])); gs=T[gf,0]; ge=T[gl,1]
    qix={int(q):i for i,q in enumerate(z['qids'])}
    for q in [r for r in map(json.loads,open(f'{B}/results/r111/lvb/{v}.jsonl')) if r['kind']=='q']:
        x=QA[q['id']]; O=nrm(z['tqo'][qix[q['id']]].astype(np.float32)); a,b=x['ev_a'],x['ev_b']; hit=np.where((gs<=b)&(ge>a))[0]
        if len(hit)==0: hit=np.array([int(np.argmin(np.abs((gs+ge)/2-(a+b)/2)))])
        Co=Go@O.T; Cx=Gx@O.T; lg=lambda r: np.array(q['lg'][r])
        m=dict(unit=v,co_ev=cen(Co[hit].max(0)),cx_ev=cen(Cx[hit].max(0)),co_max=cen(Co.max(0)),cx_max=cen(Cx.max(0)),co_mean=cen(Co.mean(0)),cx_mean=cen(Cx.mean(0)),
               ox=cen(lg('own')-lg('other')),on=cen(lg('own')-lg('carved_none')),xn=cen(lg('other')-lg('carved_none')),mox=cen(lg('masked_own')-lg('masked_other')),mon=cen(lg('masked_own')-lg('masked_none')))
        m['d_ev']=m['co_ev']-m['cx_ev']; m['d_max']=m['co_max']-m['cx_max']; m['d_mean']=m['co_mean']-m['cx_mean']; lr.append(m); LQ.append((v,x['gt']))

out2=[]; P2=out2.append
def wrong_only(recs,ykey,xkey,gtkey='gt'):
    # within each question, keep wrong options, centre within them
    rr=[]
    for r in recs:
        if 'gt' not in r: continue
        w=[i for i in range(len(r[ykey])) if i!=r['gt']]
        rr.append(dict(unit=r['unit'],y=cen(r[ykey][w]),x=cen(r[xkey][w])))
    return corr(rr,'y','x'), len(rr)
P2('## 去掉“正确选项”混杂后的检验（只在每题 3 个错误选项之间比较：读片段是否把分数推向 WeMM 更喜欢的那个错误选项）\n')
P2('| 数据 | 情况 | 本视频−别的视频 vs 余弦差（证据段） | vs 余弦差（所有段平均） | 本视频−不读 vs 本视频证据段余弦 | 别的视频−不读 vs 本视频证据段余弦（对照：别的视频读不到本视频内容） | 别的视频−不读 vs 别的视频所有段平均余弦 |')
P2('|---|---|---|---|---|---|---|')
for k in ('keep2','del2','keep8','del8'):
    a=wrong_only(recs,k+'_ox','d_ev')[0]; b=wrong_only(recs,k+'_ox','d_mean')[0]; c=wrong_only(recs,k+'_on','co_ev')[0]; d=wrong_only(recs,k+'_xn','co_ev')[0]; e=wrong_only(recs,k+'_xn','cx_mean')[0]
    P2(f'| 验证 | {k} | {a} | {b} | {c} | {d} | {e} |')
P2(f"| 验证 | 全选项对照 keep2：别的视频−不读 vs 本视频证据段余弦 | {corr(recs,'keep2_xn','co_ev')} | | | | |")


P('\n## LVBench 314 题（20 个视频，1256 个选项）\n')
P('| 读法 | vs 证据组余弦差（本视频−别的视频） | vs 所有组取最大差 | vs 所有组平均差 | 变化最大的选项 = WeMM 证据组差值第一 |'); P('|---|---|---|---|---|')
for y,lab in (('ox','细节库在：本视频−别的视频'),('mox','遮掉细节库：本视频−别的视频')):
    P(f"| {lab} | {corr(lr,y,'d_ev')} | {corr(lr,y,'d_max')} | {corr(lr,y,'d_mean')} | {top(lr,y,'d_ev')} |")
P(f"\n本视频−不读 vs 本视频证据组余弦 {corr(lr,'on','co_ev')}；vs 所有组平均 {corr(lr,'on','co_mean')}；遮掉细节库 本视频−不读 vs 证据组 {corr(lr,'mon','co_ev')}；vs 所有组平均 {corr(lr,'mon','co_mean')}")
for y in ('on','xn','mon'): P(f"- LVBench {y} 各字母位置平均变化: " + ' '.join(f"{v:+.3f}" for v in np.mean([r[y] for r in lr if len(r[y])==4],0)))

for r,(v,q) in zip(lr,LQ): r['gt']=q
def wrong_only_l(y,x): return wrong_only(lr,y,x)[0]
P2(f"| LVBench | 细节库在 | {wrong_only_l('ox','d_ev')} | {wrong_only_l('ox','d_mean')} | {wrong_only_l('on','co_ev')} | {wrong_only_l('xn','co_ev')} | {wrong_only_l('xn','cx_mean')} |")
P2(f"| LVBench | 遮掉细节库 | {wrong_only_l('mox','d_ev')} | {wrong_only_l('mox','d_mean')} | {wrong_only_l('mon','co_ev')} | | |")
P2(f"| LVBench | 全选项对照：别的视频−不读 vs 本视频证据组余弦 | {corr(lr,'xn','co_ev')} | | | | |")
open(f'{OD}/rr_option2.md','w').write('\n'.join(out2)); print('\n'.join(out2))


open(f'{OD}/rr_option.md','w').write('\n'.join(out)); print('\n'.join(out))

