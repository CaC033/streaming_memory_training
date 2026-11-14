
import json,glob,os,numpy as np,collections,csv,itertools
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
R=B+'/results/r111/train'; OUT=B+'/analysis_ovo111/stats_design'
NB=5000; rng=np.random.default_rng(0)
dirs=['val_step0','val_step50','val_step100','val_step150','diag_step100','diag_step150']
data={d:{} for d in dirs}; meta={}; gpu={d:{} for d in dirs}; smeta={}
for d in dirs:
    for f in sorted(glob.glob(f'{R}/{d}/*.jsonl')):
        s=os.path.basename(f)[:-6]
        for line in open(f):
            r=json.loads(line)
            if r['kind']=='q':
                k=(s,r['id']); data[d][k]=r['lg']
                meta.setdefault(k,{x:r.get(x) for x in ['gt','target','stem','is_target','whole','dist','relpos','ev_segs','blind']})
            elif r['kind']=='stream':
                gpu[d][s]=r['gpu']; smeta[s]=dict(nT=r['nT'],nC=r['nC'],pieces=r['pieces'])
keys=sorted(meta); streams=sorted(set(k[0] for k in keys)); S=len(streams)
sidx=np.array([streams.index(k[0]) for k in keys]); gt=np.array([meta[k]['gt'] for k in keys])
assert all(set(data[d])==set(keys) for d in dirs), [len(data[d]) for d in dirs]
L=[]
def P(*a): L.append(' '.join(str(x) for x in a))
def cor(d,rd): return np.array([int(np.argmax(data[d][k][rd])==meta[k]['gt']) for k in keys])
def lpg(d,rd):
    out=[]
    for k in keys:
        x=np.array(data[d][k][rd],float); x=x-x.max(); out.append(x[meta[k]['gt']]-np.log(np.exp(x).sum()))
    return np.array(out)
W=rng.multinomial(S,[1/S]*S,size=NB)  # stream bootstrap weights (shared across contrasts)
def boot(v, sid=None, Wm=None, mask=None):
    sid=sidx if sid is None else sid; Wm=W if Wm is None else Wm
    v=np.asarray(v,float)
    if mask is not None: v=v*mask
    ss=np.bincount(sid,weights=v,minlength=Wm.shape[1]); b=Wm@ss; o=v.sum()
    lo,hi=np.percentile(b,[2.5,97.5]); se=b.std()
    p=np.mean(np.abs(b-o)>=abs(o)) if o!=0 else 1.0
    return o,lo,hi,se,p
def fmt(t,dec=0):
    o,lo,hi,se,p=t
    f=(lambda x:f'{x:+.{dec}f}')
    return f'{f(o)} [{f(lo)}, {f(hi)}] | SE {se:.{max(dec,1)}f} | MDE {2.8*se:.{max(dec,1)}f} | p {p:.3f}'
gpus=sorted(set(g for d in dirs for g in gpu[d].values()))
P('## 0 基本信息'); P('题数',len(keys),'流数',S,'GPU 型号',gpus)
for d in dirs: P(d, dict(collections.Counter(gpu[d].values())))
# ---------- 1. rerun noise ----------
P('\n## 1 重跑波动')
P('\n### 1a 与训练参数无关的读法，在 6 个作业间两两比较（每对作业：同型号卡的流 / 跨型号卡的流）')
P('| 读法 | 作业 A | 作业 B | 同型号流数 | 同型号：题数 / 对错不同 / logit 不逐位相同的题 | 跨型号流数 | 跨型号：题数 / 对错不同 / logit 不逐位相同 | 答对数 A − B |')
P('|---|---|---|---|---|---|---|---|')
indep=['qonly','none_2048','none_8192','del_none_2048','del_none_8192']
agg=collections.defaultdict(lambda:[0,0,0])
for rd in indep:
    for a,b in itertools.combinations(dirs,2):
        ca,cb=cor(a,rd),cor(b,rd)
        same=np.array([gpu[a][k[0]]==gpu[b][k[0]] for k in keys])
        ne=np.array([data[a][k][rd]!=data[b][k][rd] for k in keys])
        fl=ca!=cb
        ns=len({k[0] for k,s in zip(keys,same) if s}); nx=S-ns
        P(f'| {rd} | {a} | {b} | {ns} | {same.sum()} / {fl[same].sum()} / {ne[same].sum()} | {nx} | {(~same).sum()} / {fl[~same].sum()} / {ne[~same].sum()} | {ca.sum()-cb.sum():+d} |')
        for tag,m in (('same',same),('cross',~same)):
            agg[(rd,tag)][0]+=m.sum(); agg[(rd,tag)][1]+=fl[m].sum(); agg[(rd,tag)][2]+=ne[m].sum()
P('\n汇总（所有作业对合计，题×作业对）：')
P('| 读法 | 同型号：题次 / 对错翻转 / logit 不同 | 跨型号：题次 / 对错翻转（率）/ logit 不同 |'); P('|---|---|---|')
for rd in indep:
    s_,x_=agg[(rd,'same')],agg[(rd,'cross')]
    P(f'| {rd} | {s_[0]} / {s_[1]} / {s_[2]} | {x_[0]} / {x_[1]} ({x_[1]/max(x_[0],1):.3f}) / {x_[2]} |')
P('\n### 1b 同一参数、两次独立作业：第 100/150 步验证作业 vs 诊断作业')
dep=['none','own','other','del_none','del_own','del_other']
for st in ('100','150'):
    a,b=f'val_step{st}',f'diag_step{st}'
    same=np.array([gpu[a][k[0]]==gpu[b][k[0]] for k in keys])
    P(f'\n第 {st} 步：{a} vs {b}；同型号卡的流 {len({k[0] for k,s in zip(keys,same) if s})} 条（{same.sum()} 题）')
    P('| 读法 | 答对 A | 答对 B | 对错不同（同型号 / 跨型号）| logit 不逐位相同（同 / 跨）|'); P('|---|---|---|---|---|')
    for bud in ('2048','8192'):
        for rd in dep:
            k_=f'{rd}_{bud}'; ca,cb=cor(a,k_),cor(b,k_); fl=ca!=cb
            ne=np.array([data[a][k][k_]!=data[b][k][k_] for k in keys])
            P(f'| {k_} | {ca.sum()} | {cb.sum()} | {fl[same].sum()} / {fl[~same].sum()} | {ne[same].sum()} / {ne[~same].sum()} |')
    P('| 对比 | 作业 A | 作业 B | 两作业之差 | 两作业翻转题数之和（重跑方差的粗估）|'); P('|---|---|---|---|---|')
    for bud in ('2048','8192'):
        for pre in ('','del_'):
            x=f'{pre}own_{bud}'; y=f'{pre}other_{bud}'
            da=cor(a,x).sum()-cor(a,y).sum(); db=cor(b,x).sum()-cor(b,y).sum()
            nf=(cor(a,x)!=cor(b,x)).sum()+(cor(a,y)!=cor(b,y)).sum()
            P(f'| {x} − {y} | {da:+d} | {db:+d} | {da-db:+d} | {nf}（SD≈{np.sqrt(nf/2):.1f}）|')
# ---------- 2. bootstrap/MDE ----------
P('\n## 2 按流自助（20 条流，5000 次）：差值 [95%] | SE | MDE=2.8×SE | 自助 p')
fam=[]
def hardmask(d,bud,pre):
    return (cor(d,'qonly')==0)&(cor(d,f'{pre}none_{bud}')==0)
for st in ('50','100','150'):
    d=f'val_step{st}'
    for bud in ('2048','8192'):
        for pre in ('','del_'):
            own,oth,non=cor(d,f'{pre}own_{bud}'),cor(d,f'{pre}other_{bud}'),cor(d,f'{pre}none_{bud}')
            H=hardmask(d,bud,pre)
            for sub,m in (('全部',np.ones(len(keys),bool)),('难题',H)):
                t1=boot(own-non,mask=m); t2=boot(own-oth,mask=m)
                fam.append((st,bud,pre or 'keep',sub,int(m.sum()),t1,t2))
P('| 步 | 预算 | 证据段细节 | 子集 | 题数 | 本视频 − 不读 | 本视频 − 别的视频 |'); P('|---|---|---|---|---|---|---|')
for st,bud,pre,sub,n,t1,t2 in fam: P(f'| {st} | {bud} | {pre} | {sub} | {n} | {fmt(t1)} | {fmt(t2)} |')
# Holm / BH over own-other family
ps=np.array([f[6][4] for f in fam]); m_=len(ps); order=np.argsort(ps)
holm=np.empty(m_); run=0
for i,j in enumerate(order): run=max(run,min(1,(m_-i)*ps[j])); holm[j]=run
bh=np.empty(m_); prev=1
for i in range(m_-1,-1,-1):
    j=order[i]; prev=min(prev,ps[j]*m_/(i+1)); bh[j]=prev
P(f'\n多重比较：本视频 − 别的视频 共 {m_} 个检验（3 个检查点 × 2 预算 × 删/不删 × 全部/难题）')
P('| 步 | 预算 | 情况 | 子集 | 差 | 原始 p | Holm p | BH q |'); P('|---|---|---|---|---|---|---|---|')
for i,(st,bud,pre,sub,n,t1,t2) in enumerate(fam):
    if ps[i]<0.2: P(f'| {st} | {bud} | {pre} | {sub} | {t2[0]:+.0f} | {ps[i]:.4f} | {holm[i]:.3f} | {bh[i]:.3f} |')
# continuous margin
P('\n### 2b 连续量：正确字母的对数概率（四个字母内归一化），本视频 − 别的视频 的题平均，按流自助')
P('| 步 | 预算 | 情况 | 全部 250 题 | 难题 |'); P('|---|---|---|---|---|')
for st in ('50','100','150'):
    d=f'val_step{st}'
    for bud in ('2048','8192'):
        for pre in ('','del_'):
            dl=lpg(d,f'{pre}own_{bud}')-lpg(d,f'{pre}other_{bud}'); H=hardmask(d,bud,pre)
            a=boot(dl/len(keys)); h=boot(dl/H.sum(),mask=H)
            P(f'| {st} | {bud} | {pre or "keep"} | {a[0]:+.4f} [{a[1]:+.4f}, {a[2]:+.4f}] p {a[4]:.3f} | {h[0]:+.4f} [{h[1]:+.4f}, {h[2]:+.4f}] p {h[4]:.3f} |')
# diag contrasts mean/zero
P('\n### 2c 诊断作业：本视频 − 平均段、平均段 − 别的视频（全部 / 难题）')
P('| 步 | 预算 | 情况 | 子集 | 题数 | 本视频 − 平均段 | 平均段 − 别的视频 |'); P('|---|---|---|---|---|---|---|')
for st in ('100','150'):
    d=f'diag_step{st}'
    for bud in ('2048','8192'):
        for pre in ('','del_'):
            own,oth,mea=cor(d,f'{pre}own_{bud}'),cor(d,f'{pre}other_{bud}'),cor(d,f'{pre}mean_{bud}')
            H=hardmask(d,bud,pre)
            for sub,m in (('全部',np.ones(len(keys),bool)),('难题',H)):
                P(f'| {st} | {bud} | {pre or "keep"} | {sub} | {m.sum()} | {fmt(boot(own-mea,mask=m))} | {fmt(boot(mea-oth,mask=m))} |')
# ---------- 3. selection ----------
P('\n## 3 难题子集的挑选效应')
P('\n### 3a 同一定义在各检查点（定义用同一作业的“只给问题”和“不读片段”）')
P('| 步 | 预算 | 情况 | 题数 | 本视频 | 别的视频 | 本视频 − 别的视频 | 子集外 本视频 − 别的视频 | 子集内 − 子集外（按流自助）|'); P('|---|---|---|---|---|---|---|---|---|')
for st in ('0','50','100','150'):
    d=f'val_step{st}'
    for bud in ('2048','8192'):
        for pre in ('','del_'):
            H=hardmask(d,bud,pre); dd=cor(d,f'{pre}own_{bud}')-cor(d,f'{pre}other_{bud}')
            t=boot(np.where(H,dd,-dd))
            P(f'| {st} | {bud} | {pre or "keep"} | {H.sum()} | {cor(d,pre+"own_"+bud)[H].sum()} | {cor(d,pre+"other_"+bud)[H].sum()} | {dd[H].sum():+d} | {dd[~H].sum():+d} | {fmt(t)} |')
P('\n### 3b 第 150 步：换一个作业定义难题（用诊断作业的“只给问题/不读”挑题，再看验证作业的本视频 − 别的视频）')
a,b='val_step150','diag_step150'
P('| 预算 | 情况 | 验证作业定义题数 | 诊断作业定义题数 | 两定义都入选 | 本视频 − 别的视频（验证作业定义）| （诊断作业定义）|'); P('|---|---|---|---|---|---|---|')
for bud in ('2048','8192'):
    for pre in ('','del_'):
        Ha,Hb=hardmask(a,bud,pre),hardmask(b,bud,pre); dd=cor(a,pre+'own_'+bud)-cor(a,pre+'other_'+bud)
        P(f'| {bud} | {pre or "keep"} | {Ha.sum()} | {Hb.sum()} | {(Ha&Hb).sum()} | {fmt(boot(dd,mask=Ha))} | {fmt(boot(dd,mask=Hb))} |')
P('\n### 3c 重跑安慰剂：在第 150 步验证作业挑出的难题上，同一读法换作业（诊断作业）重跑的答对数之差')
P('| 预算 | 情况 | 题数 | 不读：诊断 − 验证（挑题读法自己重跑，回归均值）| 本视频：验证 − 诊断 | 别的视频：验证 − 诊断 | 本视频(验证) − 别的视频(诊断) | 本视频(诊断) − 别的视频(验证) |'); P('|---|---|---|---|---|---|---|---|')
for bud in ('2048','8192'):
    for pre in ('','del_'):
        H=hardmask(a,bud,pre)
        f=lambda d,x: cor(d,f'{pre}{x}_{bud}')[H].sum()
        P(f'| {bud} | {pre or "keep"} | {H.sum()} | {f(b,"none")-f(a,"none"):+d} | {f(a,"own")-f(b,"own"):+d} | {f(a,"other")-f(b,"other"):+d} | {f(a,"own")-f(b,"other"):+d} | {f(b,"own")-f(a,"other"):+d} |')
P('\n### 3d 角色互换：以某一读法答错来挑题（同时只给问题也错），比较另一读法')
P('| 步 | 预算 | 情况 | 以别的视频答错挑：题数 / 本视频 − 别的视频 | 以本视频答错挑：题数 / 别的视频 − 本视频 | 两者之差 | 以“不读”答错挑（报告定义）|'); P('|---|---|---|---|---|---|---|')
for st in ('50','100','150'):
    d=f'val_step{st}'
    for bud in ('2048','8192'):
        for pre in ('','del_'):
            q0=cor(d,'qonly')==0; o=cor(d,pre+'own_'+bud); t=cor(d,pre+'other_'+bud); n=cor(d,pre+'none_'+bud)
            H1=q0&(t==0); H2=q0&(o==0); H=q0&(n==0)
            P(f'| {st} | {bud} | {pre or "keep"} | {H1.sum()} / {(o-t)[H1].sum():+d} | {H2.sum()} / {(t-o)[H2].sum():+d} | {(o-t)[H1].sum()-(t-o)[H2].sum():+d} | {H.sum()} / {(o-t)[H].sum():+d} |')
P('\n### 3e 其他挑题口径（第 150 步验证作业，2K）：本视频 − 别的视频')
P('| 情况 | 口径 | 题数 | 差 [95%] |'); P('|---|---|---|---|')
for pre in ('','del_'):
    q0=cor(a,'qonly')==0; n0=cor(a,pre+'none_2048')==0; dd=cor(a,pre+'own_2048')-cor(a,pre+'other_2048')
    for nm,m in (('只给问题错',q0),('不读错',n0),('只给问题错且不读错',q0&n0),('只给问题对',~q0),('不读对',~n0),('盲测必须看视频 blind=1',np.array([meta[k]['blind']==1 for k in keys]))):
        t=boot(dd,mask=m); P(f'| {pre or "keep"} | {nm} | {m.sum()} | {t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}] |')
# ---------- 4. trajectory ----------
P('\n## 4 训练轨迹：本视频 − 别的视频 的步间变化（按题配对、按流自助；两检查点不同作业、部分不同卡）')
P('| 预算 | 情况 | 50→100 | 100→150 | 50→150 |'); P('|---|---|---|---|---|')
for bud in ('2048','8192'):
    for pre in ('','del_'):
        D={st:cor(f'val_step{st}',pre+'own_'+bud)-cor(f'val_step{st}',pre+'other_'+bud) for st in ('50','100','150')}
        P(f'| {bud} | {pre or "keep"} | {fmt(boot(D["100"]-D["50"]))} | {fmt(boot(D["150"]-D["100"]))} | {fmt(boot(D["150"]-D["50"]))} |')
P('\n本视频 − 不读 的步间变化')
P('| 预算 | 情况 | 50→100 | 100→150 |'); P('|---|---|---|---|')
for bud in ('2048','8192'):
    for pre in ('','del_'):
        D={st:cor(f'val_step{st}',pre+'own_'+bud)-cor(f'val_step{st}',pre+'none_'+bud) for st in ('50','100','150')}
        P(f'| {bud} | {pre or "keep"} | {fmt(boot(D["100"]-D["50"]))} | {fmt(boot(D["150"]-D["100"]))} |')
# ---------- 4b heterogeneity in val ----------
P('\n## 5a 验证集内部：按流段数、证据到提问的距离、来源分层（第 150 步，2K；本视频 − 别的视频 / 本视频 − 不读）')
qa={}
for r in json.load(open(B+'/data/vmt/qa_time.json')): qa[r['id']]=r
src=np.array([qa.get(k[1],{}).get('source','?') for k in keys])
nTv=np.array([smeta[k[0]]['nT'] for k in keys]); dist=np.array([meta[k]['dist'] if meta[k]['dist'] is not None else np.nan for k in keys],float)
P('来源计数',dict(collections.Counter(src)),'；流段数 nT 范围',nTv.min(),nTv.max(),'；距离(秒)分位',np.nanpercentile(dist,[0,33,67,100]).round(0).tolist())
def tert(x):
    q=np.nanpercentile(x,[33.3,66.7]); return np.where(x<=q[0],0,np.where(x<=q[1],1,2))
for pre in ('','del_'):
    dd=cor(a,pre+'own_2048')-cor(a,pre+'other_2048'); dn=cor(a,pre+'own_2048')-cor(a,pre+'none_2048')
    P(f'\n情况 {pre or "keep"}'); P('| 分层 | 组 | 题数 | 本视频 − 别的视频 | 本视频 − 不读 |'); P('|---|---|---|---|---|')
    for nm,g in (('流段数三分位',tert(nTv.astype(float))),('证据→提问距离三分位',tert(dist)),('来源',src)):
        for u in sorted(set(g.tolist())):
            m=g==u; t=boot(dd,mask=m); t2=boot(dn,mask=m)
            P(f'| {nm} | {u} | {m.sum()} | {t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}] | {t2[0]:+.0f} [{t2[1]:+.0f}, {t2[2]:+.0f}] |')
json.dump(dict(fam=[(f[0],f[1],f[2],f[3],f[4],list(map(float,f[5])),list(map(float,f[6]))) for f in fam]),open(OUT+'/val_stats.json','w'))
open(OUT+'/val_out.md','w').write('\n'.join(L)+'\n')
print('ok',len(L))

