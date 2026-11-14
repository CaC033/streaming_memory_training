
import json,glob,os,numpy as np,collections,csv,itertools
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
OUT=B+'/analysis_ovo111/stats_design'; L=[]
def P(*a): L.append(' '.join(str(x) for x in a))
# ---- per-stream breakdown of val hard own-other ----
R=B+'/results/r111/train/val_step150'
rows=[]
for f in sorted(glob.glob(R+'/*.jsonl')):
    s=os.path.basename(f)[:-6]
    for line in open(f):
        r=json.loads(line)
        if r['kind']=='q': rows.append((s,r))
qa={r['id']:r for r in json.load(open(B+'/data/vmt/qa_time.json'))}
def c(r,k): return int(np.argmax(r['lg'][k])==r['gt'])
P('## 6 第 150 步验证：难题上 本视频 − 别的视频 按流拆开（2K）')
P('| 流 | 题数 | 难题(保留) | 本−别(保留,难题) | 本−别(保留,全部) | 难题(删) | 本−别(删,难题) | ActivityNet 题数 |'); P('|---|---|---|---|---|---|---|---|')
per=collections.defaultdict(lambda:np.zeros(7,int))
for s,r in rows:
    q0=c(r,'qonly')==0
    for j,pre in ((0,''),(1,'del_')):
        h=q0 and c(r,pre+'none_2048')==0; d=c(r,pre+'own_2048')-c(r,pre+'other_2048')
        if pre=='': per[s][1]+=h; per[s][2]+=d*h; per[s][3]+=d
        else: per[s][4]+=h; per[s][5]+=d*h
    per[s][0]+=1; per[s][6]+=qa.get(r['id'],{}).get('source')=='ActivityNet'
tot=np.zeros(7,int)
for s in sorted(per,key=lambda s:-per[s][2]):
    v=per[s]; tot+=v; P(f'| {s} | {v[0]} | {v[1]} | {v[2]:+d} | {v[3]:+d} | {v[4]} | {v[5]:+d} | {v[6]} |')
P(f'| 合计 | {tot[0]} | {tot[1]} | {tot[2]:+d} | {tot[3]:+d} | {tot[4]} | {tot[5]:+d} | {tot[6]} |')
hk=np.array([per[s][2] for s in per]); hd=np.array([per[s][5] for s in per])
P('留一流（去掉一条流后难题差的最小值/最大值）：保留',(hk.sum()-hk).min(),(hk.sum()-hk).max(),'；删',(hd.sum()-hd).min(),(hd.sum()-hd).max())
P('难题差为正/零/负的流数：保留',(hk>0).sum(),(hk==0).sum(),(hk<0).sum(),'；删',(hd>0).sum(),(hd==0).sum(),(hd<0).sum())
# ---- LVBench ----
runs={'r111':B+'/results/r111/lvb','r107':B+'/results/r107/lvb','r106':B+'/results/r106/lvb','r104':B+'/results/r104/lvb_warm'}
LG={};V={};
for rn,d in runs.items():
    LG[rn]={};V[rn]={}
    for f in sorted(glob.glob(d+'/*.jsonl')):
        for line in open(f):
            r=json.loads(line)
            if r['kind']=='q': LG[rn][(r['video'],r['id'])]=r
            elif r['kind']=='video': V[rn][r['video']]=r
P('\n## 7 LVBench')
for rn in runs:
    k0=next(iter(LG[rn])); P(rn,'题数',len(LG[rn]),'视频',len(V[rn]),'读法',list(LG[rn][k0]['lg']),'GPU',dict(collections.Counter(v.get('gpu') for v in V[rn].values())))
keys=sorted(LG['r111']); vids=sorted(set(k[0] for k in keys)); vidx=np.array([vids.index(k[0]) for k in keys]); NV=len(vids)
for rn in runs: assert set(LG[rn])==set(keys), rn
rng=np.random.default_rng(1); W=rng.multinomial(NV,[1/NV]*NV,size=5000)
def boot(v,mask=None):
    v=np.asarray(v,float)
    if mask is not None: v=v*mask
    ss=np.bincount(vidx,weights=v,minlength=NV); b=W@ss; o=v.sum(); lo,hi=np.percentile(b,[2.5,97.5]); se=b.std()
    p=np.mean(np.abs(b-o)>=abs(o)) if o!=0 else 1.0
    return f'{o:+.0f} [{lo:+.0f}, {hi:+.0f}] | SE {se:.1f} | MDE {2.8*se:.1f} | p {p:.3f}'
def cor(rn,rd): return np.array([int(np.argmax(LG[rn][k]['lg'][rd])==LG[rn][k]['gt']) for k in keys])
def lpg(rn,rd):
    o=[]
    for k in keys:
        x=np.array(LG[rn][k]['lg'][rd],float); x-=x.max(); o.append(x[LG[rn][k]['gt']]-np.log(np.exp(x).sum()))
    return np.array(o)
P('\n### 7a 跨作业重跑：与训练参数无关的读法（只给问题、底座、划出片段预算不读、遮掉细节库不读）')
P('| 读法 | 作业 A | 作业 B | 同型号视频数 | 同型号：题 / 对错不同 / logit 不同 | 跨型号：题 / 对错不同 / logit 不同 | 答对 A | 答对 B |'); P('|---|---|---|---|---|---|---|---|')
for rd in ('qonly','base','carved_none','masked_none'):
    for a,b in itertools.combinations(runs,2):
        if rd not in LG[a][keys[0]]['lg'] or rd not in LG[b][keys[0]]['lg']: continue
        ca,cb=cor(a,rd),cor(b,rd); same=np.array([V[a][k[0]]['gpu']==V[b][k[0]]['gpu'] for k in keys])
        ne=np.array([LG[a][k]['lg'][rd]!=LG[b][k]['lg'][rd] for k in keys]); fl=ca!=cb
        nsv=len({k[0] for k,s in zip(keys,same) if s})
        P(f'| {rd} | {a} | {b} | {nsv} | {same.sum()} / {fl[same].sum()} / {ne[same].sum()} | {(~same).sum()} / {fl[~same].sum()} / {ne[~same].sum()} | {ca.sum()} | {cb.sum()} |')
P('\n### 7b 按视频自助（20 个视频，5000 次）')
P('| 对比 | ovo-111 | ovo-107 |'); P('|---|---|---|')
pairs=[('own','other'),('own','carved_none'),('other','carved_none'),('carved_none','base'),('masked_own','masked_other'),('masked_own','masked_none'),('masked_other','masked_none')]
for x,y in pairs:
    P(f'| {x} − {y} | {boot(cor("r111",x)-cor("r111",y))} | {boot(cor("r107",x)-cor("r107",y))} |')
P('\n跨作业比较（ovo-111 − ovo-107，按题配对，按视频自助；含跨作业/跨卡波动）')
for x in ('base','carved_none','own','other','masked_own'):
    P(f'- {x}: {boot(cor("r111",x)-cor("r107",x))}')
P(f'- (own − carved_none) 差中差: {boot((cor("r111","own")-cor("r111","carved_none"))-(cor("r107","own")-cor("r107","carved_none")))}')
P(f'- (own − other) 差中差: {boot((cor("r111","own")-cor("r111","other"))-(cor("r107","own")-cor("r107","other")))}')
dl=lpg('r111','own')-lpg('r111','other'); dl7=lpg('r107','own')-lpg('r107','other')
P(f'- 连续量：正确字母对数概率 本视频 − 别的视频 题平均：ovo-111 {boot(dl/len(keys)*100)}（×0.01）；ovo-107 {boot(dl7/len(keys)*100)}（×0.01）')
# hard subset on LVBench
P('\n### 7c LVBench 上用验证集同一定义的难题（只给问题错 且 划出片段预算不读也错）')
P('| 作业 | 题数 | 本视频答对 | 别的视频答对 | 本视频 − 别的视频 | 子集内 − 子集外 |'); P('|---|---|---|---|---|---|')
for rn in ('r111','r107'):
    H=(cor(rn,'qonly')==0)&(cor(rn,'carved_none')==0); d=cor(rn,'own')-cor(rn,'other')
    P(f'| {rn} | {H.sum()} | {cor(rn,"own")[H].sum()} | {cor(rn,"other")[H].sum()} | {boot(d,mask=H)} | {boot(np.where(H,d,-d))} |')
    Hm=(cor(rn,'qonly')==0)&(cor(rn,'masked_none')==0); dm=cor(rn,'masked_own')-cor(rn,'masked_other')
    P(f'| {rn} 遮掉细节库（只给问题错且遮掉不读错）| {Hm.sum()} | {cor(rn,"masked_own")[Hm].sum()} | {cor(rn,"masked_other")[Hm].sum()} | {boot(dm,mask=Hm)} | |')
# a108 WeMM cosine split
cs={}
for r in csv.DictReader(open(B+'/results/r108/a108_perq.csv')):
    if r['set']=='lvb' and r['storage']=='30s_merged': cs[(r['vid'],int(r['qid']))]=r
P('\n### 7d LVBench 分层（ovo-111；本视频 − 别的视频 / 本视频 − 划出预算不读）')
miss=[k for k in keys if k not in cs]; P('ovo-108 余弦表匹配题数',len(keys)-len(miss),'/',len(keys))
Kown=np.array([float(cs[k]['K_own']) if k in cs else np.nan for k in keys]); Koth=np.array([float(cs[k]['K_other']) if k in cs else np.nan for k in keys])
U1=np.array([float(cs[k]['U1_own']) if k in cs else np.nan for k in keys])
task=np.array([LG['r111'][k]['task'] for k in keys]); nC=np.array([V['r111'][k[0]]['nC'] for k in keys],float)
nT=np.array([V['r111'][k[0]]['nT'] for k in keys],float); G=np.array([V['r111'][k[0]]['G'] for k in keys],float)
P('每视频段数 nT 范围',nT.min(),nT.max(),'组数 G',sorted(set(G.tolist())),'合并倍数 nT/G 分位',np.percentile(nT/G,[0,50,100]).round(2).tolist(),'nC 范围',nC.min(),nC.max())
d=cor('r111','own')-cor('r111','other'); dn=cor('r111','own')-cor('r111','carved_none')
H=(cor('r111','qonly')==0)&(cor('r111','carved_none')==0)
P('| 分层 | 组 | 题数 | 本视频 − 别的视频 | 本视频 − 不读 | 难题数 | 难题上 本视频 − 别的视频 |'); P('|---|---|---|---|---|---|---|')
def tert(x):
    q=np.percentile(x,[33.3,66.7]); return np.where(x<=q[0],0,np.where(x<=q[1],1,2))
groups=[('WeMM 位置已知余弦把正确选项排第一 K_own(30 秒合并到 51 组)',Kown),('WeMM 位置未知最大余弦 U1_own',U1),('题型',task),('视频长度三分位(nC)',tert(nC))]
for nm,g in groups:
    for u in sorted(set(g.tolist()),key=str):
        m=(g==u)
        P(f'| {nm} | {u} | {m.sum()} | {boot(d,mask=m)} | {boot(dn,mask=m)} | {(m&H).sum()} | {boot(d,mask=m&H)} |')
m1=Kown==1; P('K_own=1 与 =0 之差（本视频 − 别的视频，按题率）：', f'{d[m1].mean()-d[~m1].mean():+.4f}', '；自助:')
dd=np.where(m1,d/m1.sum(),-d/(~m1).sum()); P('  ',boot(dd*100),'（×0.01）')
# ---- stage0b overlap ----
P('\n## 8 第 0b 阶段与 20 条验证流的题是否重叠')
s0=glob.glob(B+'/results/r111/stage0b/*.jsonl'); ids0=set()
for f in s0:
    for line in open(f):
        r=json.loads(line)
        if r.get('kind')=='q': ids0.add(r['id'])
idsv={r['id'] for s,r in rows}
P('第 0b 阶段文件',len(s0),'题',len(ids0),'；验证题',len(idsv),'；重叠',len(ids0&idsv))
open(OUT+'/lvb_out.md','w').write('\n'.join(L)+'\n'); print('ok',len(L))

