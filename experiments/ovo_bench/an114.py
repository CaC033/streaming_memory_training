
"""ovo-114 (2026-11-14, user-approved; ideation round 19 card 4, first_test_sha=8bfac098f87c). Zero GPU.
Option score = no-read letter score + lam * (z_j - mean_j z), z_j = max_g cos(WeMM option text j, segment g).
lam chosen on validation 209 (dedup) only (max accuracy, ties -> smallest lam); applied to LVBench 314 with
(a) unmerged 30-s segments, (b) the 51 merged groups of ovo-111. Control: other-video segments, 5 random pairings
(derangements of the 20 videos; other video's segments mapped by time proportion). Cluster bootstrap by video."""
import json, glob, os, sys, csv, collections, numpy as np, pickle
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=B+'/results/r114'
DD=pickle.load(open(B+'/analysis_ovo111/ideation19/checker1/data.pkl','rb')); VAL=DD['VAL']; LVB=DD['LVB']
nrm=lambda x: x/np.linalg.norm(x,axis=-1,keepdims=True)
right=lambda lg,gt: int(int(np.argmax(lg))==gt)
LQ=sorted(LVB['q']); VQ=sorted(VAL['q']); VIDS=sorted(LVB['videos'])
def z_of(W,O): z=(nrm(W)@nrm(O).T).max(0); return z-z.mean()
def by_prop(Wp,nT): return Wp[np.minimum(np.floor(np.arange(nT)*len(Wp)/nT).astype(int),len(Wp)-1)]
def merge(W,v): return np.stack([W[a:b+1].mean(0) for a,b in zip(v['gf'],v['gl'])])
LAMS=[0,0.5,1,2,5,10,20,50,100,200,500,1000,1e6]
# validation
Zv={q:z_of(VAL['streams'][VAL['q'][q]['stream']]['Wo'].astype(np.float32),VAL['q'][q]['O']) for q in VQ}
nv=lambda q: np.asarray(VAL['q'][q]['lgv']['none_2048'],float)
vacc={l:sum(right(nv(q)+l*Zv[q],VAL['q'][q]['gt']) for q in VQ) for l in LAMS}
LAM=min([l for l in LAMS if vacc[l]==max(vacc.values())])
print('## 验证 209 题选 λ'); print('| λ | '+' | '.join(str(l) for l in LAMS)+' |'); print('| 答对 | '+' | '.join(str(vacc[l]) for l in LAMS)+' |')
print(f'选中 λ = {LAM}（验证 209 题答对 {vacc[LAM]}；不读 {vacc[0]}；读本视频 {sum(right(VAL["q"][q]["lgv"]["own_2048"],VAL["q"][q]["gt"]) for q in VQ)}）')
# LVBench
rng=np.random.default_rng(114); PAIR=[]
while len(PAIR)<5:
    p=rng.permutation(len(VIDS))
    if all(p[i]!=i for i in range(len(VIDS))): PAIR.append({VIDS[i]:VIDS[p[i]] for i in range(len(VIDS))})
def segs(v,store,donor=None):
    vv=LVB['videos'][v]; W=vv['Wo'].astype(np.float32); nT=len(W)
    if donor is not None: W=by_prop(LVB['videos'][donor]['Wo'].astype(np.float32),nT)
    return merge(W,vv) if store=='merged51' else W
nl=lambda q: np.asarray(LVB['q'][q]['lg']['carved_none'],float); GT=lambda q: LVB['q'][q]['gt']
LV=np.array([LVB['q'][q]['video'] for q in LQ])
def boot(d,n=5000,seed=0):
    r=np.random.default_rng(seed); d=np.asarray(d,float); idx={v:np.where(LV==v)[0] for v in VIDS}; s=[]
    for _ in range(n):
        pk=r.choice(VIDS,len(VIDS)); s.append(sum(d[idx[v]].sum() for v in pk))
    return d.sum(),np.percentile(s,2.5),np.percentile(s,97.5)
fmt=lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]' if abs(t[0]-round(t[0]))>1e-9 else f'{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]'
none=np.array([right(nl(q),GT(q)) for q in LQ]); own_read=np.array([right(LVB['q'][q]['lg']['own'],GT(q)) for q in LQ])
KEY43=[q for q in LQ if own_read[LQ.index(q)]==0 and LVB['q'][q]['clip']==1 and int(np.argmax((nrm(LVB['videos'][LVB['q'][q]['video']]['Wo'].astype(np.float32)[LVB['q'][q]['ev30']])@nrm(LVB['q'][q]['O']).T).max(0))==GT(q))]
B54=[q for q in LQ if none[LQ.index(q)]==1 and own_read[LQ.index(q)]==0]
assert len(KEY43)==43 and len(B54)==54
RES={}; rows=[]
print('\n## LVBench 314 题（λ 来自验证集）')
print('| 存法 | 不读 | 晚融合·本视频 | 晚融合·别的视频（5 次配对平均） | 本视频 − 不读 | 本视频 − 别的视频 | 判定 |')
for store in ('unmerged30','merged51'):
    own=np.array([right(nl(q)+LAM*z_of(segs(LVB['q'][q]['video'],store),LVB['q'][q]['O']),GT(q)) for q in LQ])
    oth=np.mean([[right(nl(q)+LAM*z_of(segs(LVB['q'][q]['video'],store,P[LVB['q'][q]['video']]),LVB['q'][q]['O']),GT(q)) for q in LQ] for P in PAIR],0)
    oth_each=[int(sum(right(nl(q)+LAM*z_of(segs(LVB['q'][q]['video'],store,P[LVB['q'][q]['video']]),LVB['q'][q]['O']),GT(q)) for q in LQ)) for P in PAIR]
    a=boot(own-none); b=boot(own-oth)
    kill=[]; 
    if a[0]<5: kill.append('比不读多 < 5')
    if b[0]<8: kill.append('本视频−别的视频 < 8')
    RES[store]=dict(own=own,oth=oth,a=a,b=b,oth_each=oth_each)
    print(f'| {store} | {none.sum()} | {own.sum()} | {oth.sum():.1f}（{"/".join(map(str,oth_each))}） | {fmt(a)} | {fmt(b)} | {"淘汰：" + "，".join(kill) if kill else "通过"} |')
print(f'\n参照：读本视频（ovo-111 系统）{own_read.sum()}；λ→∞（只用 WeMM，平局按不读）见验证表最后一列的同一规则')
print('\n## 按题型（LVBench task；不合并 30 秒段 / 合并 51 组）')
print('| 题型 | 题数 | 不读 | 读本视频(系统) | 晚融合·30秒 | 晚融合·51组 | 别的视频·30秒 | 30秒 − 不读 | 救回（不读错→对） | 弄错（不读对→错） |')
tasks=collections.Counter(LVB['q'][q]['task'] for q in LQ)
for t,n in tasks.most_common():
    ix=[i for i,q in enumerate(LQ) if LVB['q'][q]['task']==t]; o=RES['unmerged30']['own'][ix]; m=RES['merged51']['own'][ix]; nn=none[ix]
    print(f'| {t} | {n} | {nn.sum()} | {own_read[ix].sum()} | {o.sum()} | {m.sum()} | {RES["unmerged30"]["oth"][ix].sum():.1f} | {o.sum()-nn.sum():+d} | {int(((nn==0)&(o==1)).sum())} | {int(((nn==1)&(o==0)).sum())} |')
print('\n## 难点题')
print('| 题集 | 存法 | 晚融合答对 | 相对读本视频(系统)：救回 / 弄错 | 相对不读：救回 / 弄错 | 别的视频对照答对（5 次平均） |')
for nm,Q in (('难点 1（43 题，系统全错）',KEY43),('难点 2（54 题，不读对、系统错）',B54)):
    ix=[LQ.index(q) for q in Q]
    for store in ('unmerged30','merged51'):
        o=RES[store]['own'][ix]; s=own_read[ix]; nn=none[ix]
        print(f'| {nm} | {store} | {o.sum()} | {int(((s==0)&(o==1)).sum())} / {int(((s==1)&(o==0)).sum())} | {int(((nn==0)&(o==1)).sum())} / {int(((nn==1)&(o==0)).sum())} | {RES[store]["oth"][ix].sum():.1f} |')
o=RES['unmerged30']['own']
print(f'\n全部 314 题（30 秒）：相对不读 救回 {int(((none==0)&(o==1)).sum())}、弄错 {int(((none==1)&(o==0)).sum())}；相对读本视频 救回 {int(((own_read==0)&(o==1)).sum())}、弄错 {int(((own_read==1)&(o==0)).sum())}')
# storage
print('\n## 存储')
print('| 视频 | 时长(分) | 30 秒段数 | 不合并 30 秒段 (KB, fp16) | 合并 51 组 (KB) |')
for v in VIDS:
    vv=LVB['videos'][v]; d=max(LVB['q'][q]['dur'] for q in LQ if LVB['q'][q]['video']==v); n=len(vv['Wo'])
    print(f'| {v} | {d/60:.0f} | {n} | {n*2048*2/1024:.0f} | {len(vv["gf"])*2048*2/1024:.0f} |')
ph=120*2048*2
print(f'每小时（120 段 × 2048 维 × 2 字节）= {ph} 字节 = {ph/2**20:.3f} MiB；到 0.1 GiB 需 {0.1*2**30/ph:.0f} 小时视频；合并 51 组固定 {51*2048*2/1024:.0f} KB')
with open(OD+'/an114_perq.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['id','video','task','gt','none','own_read','fuse30','fuse51','other30_mean','other51_mean','key43','b54'])
    for i,q in enumerate(LQ): w.writerow([q,LVB['q'][q]['video'],LVB['q'][q]['task'],GT(q),none[i],own_read[i],RES['unmerged30']['own'][i],RES['merged51']['own'][i],round(RES['unmerged30']['oth'][i],2),round(RES['merged51']['oth'][i],2),int(q in KEY43),int(q in B54)])
json.dump({'lam':LAM,'pairs':PAIR},open(OD+'/an114_pairs.json','w'),indent=1)

