
import json, glob, os, sys, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=f'{B}/analysis_ovo111/mechanism_repr'
FULL=[3,7,11,15,19,23]; rng=np.random.default_rng(111)
OUT={}; L=[]; P=L.append
def boot(vals, grp, n=4000, stat=np.mean):
    vals=np.asarray(vals,float); grp=np.asarray(grp); u=sorted(set(grp)); ix=[np.where(grp==v)[0] for v in u]
    bs=[]
    for _ in range(n):
        k=rng.integers(0,len(u),len(u)); ii=np.concatenate([ix[j] for j in k]); bs.append(stat(vals[ii]))
    lo,hi=np.percentile(bs,[2.5,97.5]); return float(stat(vals)),float(lo),float(hi)
def fmt(t,d=3): return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"
def spear(a,b):
    a=np.argsort(np.argsort(a)); b=np.argsort(np.argsort(b)); return float(np.corrcoef(a,b)[0,1])
def cen(x): x=np.asarray(x,float); return x-x.mean()
def marg(x,gt):  # correct option score minus mean of the others (centred-invariant)
    x=np.asarray(x,float); o=np.delete(x,gt); return x[gt]-o.mean()
# ---------------- Part 1: VideoMarathon validation diag (logits + per-head attention)
for step in ('100','150'):
    rows=[json.loads(l) for f in sorted(glob.glob(f'{B}/results/r111/train/diag_step{step}/*.jsonl')) for l in open(f)]
    Q=[r for r in rows if r['kind']=='q']; SR=[r for r in rows if r['kind']=='stream']; g=np.array(SR[0]['gates']); vid=np.array([r['target'] for r in Q])
    OUT[f'gates_{step}']=g.tolist(); nopt={n:sum(len(r['lg']['none_2048'])==n for r in Q) for n in sorted(set(len(r['lg']['none_2048']) for r in Q))}
    P(f'# 第 {step} 步，验证 {len(Q)} 题 / {len(set(vid))} 条流（选项数 {nopt}）')
    # 1a logit decomposition
    P('## 1a 片段路对四个选项分数的改变量（相对不读片段，每题减去选项平均）的分解')
    P('| 预算 | 证据段细节 | 本视频改变量平方和（每题平均） | 别的视频能解释的比例 | 平均段能解释的比例 | 空输入段能解释的比例 | 所有题共同的字母偏置占比 | 本视频与别的视频改变量的余弦（中位数） | 本视频−别的视频 正确选项相对分（95% 按流） | 本视频−平均段 | 本视频 正确选项相对分变化 | 别的视频 | 平均段 | 空输入段 |')
    P('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for bud in ('2048','8192'):
        for pre,nm in (('','保留'),('del_','删除')):
            D={k: [cen(np.array(r['lg'][f'{pre}{k}_{bud}'])-np.array(r['lg'][f'{pre}none_{bud}'])) for r in Q] for k in ('own','other','mean','zero')}
            E=np.array([(d**2).sum() for d in D['own']]); tot=E.sum()
            ex={k: 1-sum(((a-b)**2).sum() for a,b in zip(D['own'],D[k]))/tot for k in ('other','mean','zero')}
            m4=[d for d in D['own'] if len(d)==4]; mu=np.mean(m4,0); glob_=sum(((d-mu)**2).sum()*0+ (mu**2).sum() for d in m4)/tot
            cs=np.array([np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9) for a,b in zip(D['own'],D['other'])])
            M={k: np.array([marg(d,r['gt']) for d,r in zip(D[k],Q)]) for k in D}
            P(f"| {int(bud)//1024}K | {nm} | {E.mean():.3f} | {ex['other']:.2f} | {ex['mean']:.2f} | {ex['zero']:.2f} | {glob_:.2f} | {np.median(cs):.2f} | {fmt(boot(M['own']-M['other'],vid))} | {fmt(boot(M['own']-M['mean'],vid))} | {M['own'].mean():+.3f} | {M['other'].mean():+.3f} | {M['mean'].mean():+.3f} | {M['zero'].mean():+.3f} |")
            OUT[f'vm{step}_{bud}_{pre}decomp']=dict(E=float(E.mean()),ex=ex,glob=float(glob_),cos_med=float(np.median(cs)),m={k:float(M[k].mean()) for k in M})
    # 1b per-head attention summary (own read, kept)
    for bud in ('2048','8192'):
        A=[r['att'][bud] for r in Q]; uni=np.array([a['n_ev']/a['G'] for a in A]); G=np.array([a['G'] for a in A])
        SH=np.array([[a[str(li)]['share'] for li in FULL] for a in A]); NE=np.array([[a[str(li)]['nent'] for li in FULL] for a in A])
        MU=SH/uni[:,None,None]; w=np.abs(g)/np.abs(g).sum()
        if bud=='2048':
            P(f'## 1b 每个（层，头）：门值、证据组倍数（份额/均匀值，题平均）、归一化熵；第 {step} 步，2K，读本视频不删')
            P('| 层 | ' + ' | '.join(f'头{h}' for h in range(8))+' |'); P('|---|'+'---|'*8)
            for j,li in enumerate(FULL):
                P(f'| {li} | ' + ' | '.join(f'{g[j,h]:+.2f} / {MU[:,j,h].mean():.2f} / {NE[:,j,h].mean():.2f}' for h in range(8))+' |')
        # weighted evidence share of the whole gated path
        wsh=(SH*w).sum((1,2)); P(f'- {int(bud)//1024}K：按 |g| 加权，整个门控路径的注意力里证据组占 {wsh.mean():.4f}，均匀时 {uni.mean():.4f}（倍数 {(wsh/uni).mean():.2f}）；按 |g| 加权的归一化熵 {(NE*w).sum((1,2)).mean():.3f}')
        # positional test: evidence relative position within the section
        evp=np.array([np.mean(r['ev_segs'])/(max(a['G']-1,1)) for r,a in zip(Q,A)])
        wm=(MU*w).sum((1,2)); bins=np.digitize(evp,[1/3,2/3])
        P(f'- {int(bud)//1024}K：证据在片段区里的相对位置（0=最早，1=最新）与 |g| 加权证据倍数的秩相关 {spear(evp,wm):+.3f}；三分位（早/中/晚）的加权倍数 ' + ' / '.join(f'{wm[bins==b].mean():.2f}（{(bins==b).sum()} 题）' for b in range(3)))
        per_layer=[spear(evp,MU[:,j,:].mean(1)) for j in range(6)]
        P('  - 各层（头平均）倍数与证据相对位置的秩相关：'+'，'.join(f'第 {li} 层 {c:+.2f}' for li,c in zip(FULL,per_layer)))
        OUT[f'vm{step}_{bud}_pos']=dict(rho=spear(evp,wm),terc=[float(wm[bins==b].mean()) for b in range(3)],per_layer=per_layer,wsh=float(wsh.mean()),uni=float(uni.mean()))
        # relation to answers
        def rt(k): return np.array([float(np.argmax(r['lg'][k])==r['gt']) for r in Q])
        rn,ro,rx,rm=rt(f'none_{bud}'),rt(f'own_{bud}'),rt(f'other_{bud}'),rt(f'mean_{bud}')
        Mo=np.array([marg(np.array(r['lg'][f'own_{bud}'])-np.array(r['lg'][f'none_{bud}']),r['gt']) for r in Q]); Mx=np.array([marg(np.array(r['lg'][f'other_{bud}'])-np.array(r['lg'][f'none_{bud}']),r['gt']) for r in Q])
        Mm=np.array([marg(np.array(r['lg'][f'mean_{bud}'])-np.array(r['lg'][f'none_{bud}']),r['gt']) for r in Q])
        grp={'不读错→读本视频对':(rn==0)&(ro==1),'不读对→读本视频错':(rn==1)&(ro==0),'都对':(rn==1)&(ro==1),'都错':(rn==0)&(ro==0)}
        P(f'- {int(bud)//1024}K 按“不读片段 / 读本视频”对错分组：' + '；'.join(f'{k} {m.sum()} 题，加权倍数 {wm[m].mean():.2f}，其中读别的视频也对 {int(rx[m].sum())}、读平均段也对 {int(rm[m].sum())}' for k,m in grp.items()))
        P(f'  - 加权证据倍数与“本视频−别的视频”正确选项相对分之差的秩相关 {spear(wm,Mo-Mx):+.3f}；与“本视频−平均段”之差 {spear(wm,Mo-Mm):+.3f}（250 题）')
        # strongest-evidence heads only: top 5 heads by mean multiple among |g|>0.1
        hm=MU.mean(0); cand=[(hm[j,h],j,h) for j in range(6) for h in range(8) if abs(g[j,h])>0.1]; cand.sort(reverse=True)
        P('  - |g|>0.1 的头里证据倍数最高的 5 个：' + '，'.join(f'第 {FULL[j]} 层头 {h}（g {g[j,h]:+.2f}，{m:.2f} 倍，与证据相对位置秩相关 {spear(evp,MU[:,j,h]):+.2f}）' for m,j,h in cand[:5]))
        OUT[f'vm{step}_{bud}_ans']={k:dict(n=int(m.sum()),wm=float(wm[m].mean())) for k,m in grp.items()}
        OUT[f'vm{step}_{bud}_rho_gain']=[spear(wm,Mo-Mx),spear(wm,Mo-Mm)]
    P('')
# ---------------- Part 2: LVBench full per-group attention (own / other) and logits
QALL={x['id']:x for x in map(json.loads,open(f'{B}/data/lvb_full_stream.jsonl'))}
rows=[json.loads(l) for f in sorted(glob.glob(f'{B}/results/r111/lvb/*.jsonl')) for l in open(f)]; LQ={r['id']:r for r in rows if r['kind']=='q'}
recs=[]
for f in sorted(glob.glob(f'{B}/results/r111/lvb/*.att.npz')):
    z=np.load(f); v=os.path.basename(f)[:-8]; tl=z['tiles']; gf,gl=z['groups_first'],z['groups_last']; G=len(gf); gates=z['gates']
    for i,q in enumerate(z['qids']):
        x=QALL[int(q)]; ea,eb=float(x['ev_a']),float(x['ev_b']); hit=(tl[:,0]<=eb)&(tl[:,1]>ea)
        if not hit.any(): hit=np.zeros(len(tl),bool); hit[int(np.argmin(np.abs(tl.mean(1)-(ea+eb)/2)))]=True
        eg=np.array([hit[gf[k]:gl[k]+1].any() for k in range(G)])
        recs.append(dict(v=v,q=int(q),po=z['grp_own'][i][...,:G].astype(float),px=z['grp_other'][i][...,:G].astype(float),eg=eg,G=G,nseg=gl-gf+1,lg=LQ[int(q)]['lg'],gt=LQ[int(q)]['gt'],task=LQ[int(q)]['task']))
Gs=sorted(set(r['G'] for r in recs)); P(f'# LVBench {len(recs)} 题，{len(set(r["v"] for r in recs))} 个视频，组数 {Gs}')
w=np.abs(gates)/np.abs(gates).sum(); vv=np.array([r['v'] for r in recs])
PO=np.stack([r['po'] for r in recs]); PX=np.stack([r['px'] for r in recs])   # (Q,6,8,G)
G=PO.shape[-1]; u=1.0/G
T=PO.mean(0)   # slot template over all questions/videos
V={v:PO[vv==v].mean(0) for v in set(vv)}; VM=np.stack([V[v] for v in vv])
tot=((PO-u)**2).sum(-1); slot=((T[None]-u)**2).sum(-1).repeat(len(PO),0) if False else np.broadcast_to(((T-u)**2).sum(-1),tot.shape)
vid_=((VM-T[None])**2).sum(-1); qq=((PO-VM)**2).sum(-1); ox=((PO-PX)**2).sum(-1)
def wsum(a): return float((a.mean(0)*w).sum()/((tot.mean(0))*w).sum())
P('## 2a 门控路径各组注意力的偏离均匀部分（平方和）分解：所有视频共同的槽位模板 / 视频特有 / 同一视频内随题目变化；以及换成别的视频段（同槽位）后的变化。按 |g| 加权，48 个头')
P(f'- 槽位模板 {wsum(slot):.2f}，视频特有 {wsum(vid_):.2f}，随题目变化 {wsum(qq):.2f}（三者相加 = 1）；换别的视频段引起的变化相当于总偏离的 {wsum(ox):.2f}')
P('| 层 | 槽位模板 | 视频特有 | 随题目 | 换别的视频段 | 归一化熵 | 最后一组份额 | 第一组份额 | 证据倍数 本视频 | 证据倍数 别的视频 |'); P('|---|---|---|---|---|---|---|---|---|---|')
ent=-(PO*np.log(PO+1e-12)).sum(-1)/np.log(G)
mo=np.array([[[ (r['po'][l,h][r['eg']].sum())/(r['eg'].sum()/G) for h in range(8)] for l in range(6)] for r in recs]); mx=np.array([[[ (r['px'][l,h][r['eg']].sum())/(r['eg'].sum()/G) for h in range(8)] for l in range(6)] for r in recs])
for l in range(6):
    t_=tot[:,l].mean(0); 
    P(f"| {FULL[l]} | {(slot[:,l].mean(0)/t_).mean():.2f} | {(vid_[:,l].mean(0)/t_).mean():.2f} | {(qq[:,l].mean(0)/t_).mean():.2f} | {(ox[:,l].mean(0)/t_).mean():.2f} | {ent[:,l].mean():.3f} | {PO[:,l,:,-1].mean():.3f} | {PO[:,l,:,0].mean():.3f} | {mo[:,l].mean():.2f} | {mx[:,l].mean():.2f} |")
OUT['lvb_decomp']=dict(slot=wsum(slot),video=wsum(vid_),question=wsum(qq),other=wsum(ox))
# slot template shape: share of late groups
lastk=(T[...,-5:].sum(-1)*w).sum(); P(f'- 按 |g| 加权，槽位模板里最后 5 组共占 {lastk:.3f}（均匀 {5*u:.3f}）；最后 1 组 {(T[...,-1]*w).sum():.3f}（均匀 {u:.3f}）')
# log-score spreads
SO=np.log(PO+1e-12); SX=np.log(PX+1e-12)
sp=SO.std(-1); spd=(SO-SX).std(-1); SOc=SO-SO.mean(-1,keepdims=True); svm=np.stack([SOc[vv==v].mean(0) for v in vv]); spq=(SOc-svm).std(-1)
P(f'- 组间“分数”（log 注意力）的标准差，按 |g| 加权：本视频 {(sp.mean(0)*w).sum():.3f}；同一槽位本视频减别的视频的标准差 {(spd.mean(0)*w).sum():.3f}；同视频内随题目变化的标准差 {(spq.mean(0)*w).sum():.3f}（单位：自然对数，每组 10 个条目之和）')
OUT['lvb_spread']=dict(own=float((sp.mean(0)*w).sum()),own_minus_other=float((spd.mean(0)*w).sum()),within_video_q=float((spq.mean(0)*w).sum()))
# merge count effect: attention per group vs number of segments in it
ns=np.stack([r['nseg'] for r in recs]).astype(float)
rho_ns=[spear(np.log(ns).ravel(), (PO[:,l]*w[l][None,:,None]).sum(1).ravel()) for l in range(6)]
P('- 组注意力（各层按 |g| 加权头）与组内段数的秩相关：'+'，'.join(f'第 {li} 层 {c:+.2f}' for li,c in zip(FULL,rho_ns)))
# evidence multiple vs answers
wmo=(mo*w).sum((1,2)); wmx=(mx*w).sum((1,2))
def rr(k): return np.array([float(np.argmax(r['lg'][k])==r['gt']) for r in recs])
cn,co,cx=rr('carved_none'),rr('own'),rr('other')
Mo=np.array([marg(cen(np.array(r['lg']['own'])-np.array(r['lg']['carved_none'])),r['gt']) for r in recs]); Mx=np.array([marg(cen(np.array(r['lg']['other'])-np.array(r['lg']['carved_none'])),r['gt']) for r in recs])
P(f'- |g| 加权证据倍数：本视频 {wmo.mean():.2f}，别的视频 {wmx.mean():.2f}；本视频减别的视频 {fmt(boot(wmo-wmx,vv),3)}（按视频自助）')
for k,m in {'不读错→读本视频对':(cn==0)&(co==1),'不读对→读本视频错':(cn==1)&(co==0),'都对':(cn==1)&(co==1),'都错':(cn==0)&(co==0)}.items():
    P(f'  - {k} {int(m.sum())} 题：加权证据倍数 本视频 {wmo[m].mean():.2f} / 别的视频 {wmx[m].mean():.2f}；读别的视频也对 {int(cx[m].sum())}')
P(f'  - 加权证据倍数（本视频−别的视频）与正确选项相对分（本视频−别的视频）的秩相关 {spear(wmo-wmx,Mo-Mx):+.3f}')
# LVBench logit decomposition
P('## 2b LVBench 四个选项分数改变量（相对“划出片段预算、不读片段”）的分解')
for base,a,b in (('carved_none','own','other'),('masked_none','masked_own','masked_other')):
    Da=[cen(np.array(r['lg'][a])-np.array(r['lg'][base])) for r in recs]; Db=[cen(np.array(r['lg'][b])-np.array(r['lg'][base])) for r in recs]
    tot_=sum((d**2).sum() for d in Da); exb=1-sum(((x-y)**2).sum() for x,y in zip(Da,Db))/tot_; m4=[d for d in Da if len(d)==4]; mu=np.mean(m4,0); gl_=len(m4)*(mu**2).sum()/tot_
    cs=np.array([np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-9) for x,y in zip(Da,Db)])
    ma=np.array([marg(d,r['gt']) for d,r in zip(Da,recs)]); mb=np.array([marg(d,r['gt']) for d,r in zip(Db,recs)])
    P(f'- {a} 相对 {base}：每题改变量平方和 {np.mean([(d**2).sum() for d in Da]):.3f}，别的视频能解释 {exb:.2f}，所有题共同的字母偏置占 {gl_:.2f}（偏置向量 {np.round(mu,3).tolist()}），余弦中位数 {np.median(cs):.2f}；正确选项相对分 本视频 {ma.mean():+.3f}，别的视频 {mb.mean():+.3f}，差 {fmt(boot(ma-mb,vv))}')
    OUT[f'lvb_{a}']=dict(E=float(np.mean([(d**2).sum() for d in Da])),ex=float(exb),glob=float(gl_),cos=float(np.median(cs)),ma=float(ma.mean()),mb=float(mb.mean()))
# compare with VM: letter bias of VM (2K kept)
json.dump(OUT,open(f'{OD}/a111m_out.json','w'),indent=1)
open(f'{OD}/a111m_out.md','w').write('\n'.join(L)+'\n'); print('\n'.join(L))

