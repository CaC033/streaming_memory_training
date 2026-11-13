
import json, glob, numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
OUT='analysis_ovo94/mechanism_repr'
FULL=[3,7,11,15,19,23,27,31]
VALL=json.load(open('data/qsel51.json'))['videos']
G65=pd.read_csv('results/r65/an65_perq.csv').set_index('id')
QX={}
for l in open('data/lvb_full_stream.jsonl'):
    x=json.loads(l); QX[x['id']]=x
O=[]
def P(*a): O.append(' '.join(str(x) for x in a))
def cm(lg,gt):
    lg=np.array(lg,float); o=lg.copy(); o[gt]=-np.inf; return int(np.argmax(lg)==gt), float(lg[gt]-o.max())
def rd(path):
    Qs=[];Vs={}
    for f in sorted(glob.glob(path+'/*.jsonl')):
        for l in open(f):
            x=json.loads(l)
            if x['kind']=='q': Qs.append(x)
            else: Vs[x['video']]=x
    return Qs,Vs
def tiles_for(v,nC):
    z=np.load(f'results/r83/v/{v}.npz'); T=[(int(a),int(b)) for a,b in z['tiles']]; W=z['tile'].astype(np.float32)
    keep=[t for t,(a,b) in enumerate(T) if b<=nC]; return [T[t] for t in keep], W[keep]
def Wsrc(v,nC,src):
    T,Wo=tiles_for(v,nC)
    if src=='own': return T,Wo
    u=VALL[(VALL.index(v)+1)%len(VALL)]; Wu=np.load(f'results/r83/v/{u}.npz')['tile'].astype(np.float32); return T,Wu[np.arange(len(T))%len(Wu)]
def merge(W,gmax):
    G=[]
    for t in range(len(W)):
        G.append(dict(w=np.asarray(W[t],np.float64),m=[t]))
        while len(G)>gmax:
            Wn=np.stack([g['w']/np.linalg.norm(g['w']) for g in G]); s=(Wn[:-1]*Wn[1:]).sum(1); g_=int(np.argmax(s))
            a,b=G[g_],G[g_+1]; c1,c2=len(a['m']),len(b['m'])
            G[g_]=dict(w=(c1*a['w']+c2*b['w'])/(c1+c2),m=a['m']+b['m']); del G[g_+1]
    return G
GC={}
def groups(v,nC,src,gmax):
    k=(v,nC,src,gmax)
    if k not in GC: T,W=Wsrc(v,nC,src); GC[k]=(T,merge(W,gmax))
    return GC[k]
def evt_of(T,i):
    x=QX[i]; a,b=min(x['ev_a'],x['ev_b']),max(x['ev_a'],x['ev_b'])
    return {t for t,(p,q) in enumerate(T) if p<b+1e-6 and q>a}
def evg_of(G,evt): return [g for g,gg in enumerate(G) if evt & set(gg['m'])]
def auc(score,pos):
    pos=np.asarray(pos,bool)
    if pos.all() or (~pos).all(): return np.nan
    r=rankdata(score); n1=pos.sum(); n0=(~pos).sum(); return (r[pos].sum()-n1*(n1+1)/2)/(n1*n0)
RNG=np.random.default_rng(0)
def boot(vals,vids,B=4000,fn=np.nanmean):
    vals=np.asarray(vals,float); vids=np.asarray(vids); u=np.unique(vids); idx={x:np.where(vids==x)[0] for x in u}
    st=[]
    for _ in range(B):
        s=RNG.choice(u,len(u)); ii=np.concatenate([idx[x] for x in s]); st.append(fn(vals[ii]))
    return fn(vals), np.nanpercentile(st,2.5), np.nanpercentile(st,97.5)
def fm(t): return f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'
def cls(c0,c1): return {(0,1):'变对',(1,0):'变错',(1,1):'都对',(0,0):'都错'}[(c0,c1)]
CL=['变对','变错','都对','都错']
def qinfo(i):
    x=QX[i]; a,b=min(x['ev_a'],x['ev_b']),max(x['ev_a'],x['ev_b']); g=G65.loc[i]
    return dict(evlen=b-a, grp=('strict' if g['strict'] else 'reverse' if g['reverse'] else 'bothright' if g['bothright'] else 'neither'))
# =================== r88 ===================
Q88,V88=rd('results/r88/v'); P('# ovo-94 机制与表示层分析（只用已有转储）\n'); P('## A. ovo-88（段 KV 另存在流外，读全部段 vs 底座；别的视频段做对照）\n')
rows=[]; bad=0
for x in Q88:
    v=x['video']; nC=x['nC']; i=x['id']
    To,Go=groups(v,nC,'own',102); Tx,Gx=groups(v,nC,'other',102); evt=evt_of(To,i)
    evo=evg_of(Go,evt); evx=evg_of(Gx,evt)
    ok=(evo==x['sel']['F']) and (evx==x['sel']['evx']) and ([len(g['m']) for g in Go]==V88[v]['info']['own']['counts_end'])
    bad+= (not ok)
    cb,mb=cm(x['lg']['base'],x['gt']); ca,ma=cm(x['lg']['A'],x['gt']); cx,mx=cm(x['lg']['B'],x['gt'])
    r=dict(id=i,video=v,task=x['task'],cb=cb,ca=ca,cx=cx,mb=mb,ma=ma,mx=mx,clsA=cls(cb,ca),clsB=cls(cb,cx),ntiles=len(To),nev=len(evt),
           uni_o=sum(len(Go[g]['m']) for g in evo)/len(To), uni_x=sum(len(Gx[g]['m']) for g in evx)/len(Tx), uni_o_g=len(evo)/len(Go), **qinfo(i))
    for j,l in enumerate(FULL):
        sb=x['sh']['base'][j]; sa=x['sh']['A'][j]; sx=x['sh']['B'][j]
        r[f'segA{l}']=sa[3]; r[f'segB{l}']=sx[3]; r[f'evA{l}']=x['ev_share']['A'][j]; r[f'evB{l}']=x['ev_share']['B'][j]
        for k,nm in enumerate(['pre','old','rec']): r[f'{nm}0_{l}']=sb[k]; r[f'{nm}A_{l}']=sa[k]; r[f'{nm}B_{l}']=sx[k]
        r[f'rest0_{l}']=1-sum(sb); r[f'restA_{l}']=1-sum(sa)
    rows.append(r)
D=pd.DataFrame(rows); D.to_csv(f'{OUT}/r88_perq.csv',index=False)
P(f'重建分组核对：{len(D)} 题中证据组/别的视频证据组/计数与转储不一致的题数 = {bad}')
P(f'底座答对 {D.cb.sum()}，读本视频全部段 {D.ca.sum()}，读别的视频全部段 {D.cx.sum()}')
P('读本视频全部段 vs 底座 的题数：'+'，'.join(f'{c} {int((D.clsA==c).sum())}' for c in CL))
P('读别的视频全部段 vs 底座 的题数：'+'，'.join(f'{c} {int((D.clsB==c).sum())}' for c in CL))
# (1) seg share and evidence enrichment per layer by class
P('\n### A1 段路区份额与证据组富集度（按层；最后一个问题 token，头平均）\n')
P('富集度 = (证据组份额 / 段路区份额) ÷ 均匀值；均匀值 = 证据组含的 30 秒段数 / 全部段数（合并组带 log(计数) 偏置，所以按段数算均匀）。只统计均匀值 < 0.5 的题（证据覆盖不到一半视频）。每格：题平均（几何平均）。')
Dn=D[D.uni_o<0.5]; P(f'均匀值 < 0.5 的题：{len(Dn)} / {len(D)}；其中 '+'，'.join(f'{c} {int((Dn.clsA==c).sum())}' for c in CL))
hdr='| 题组 | 题数 | '+' | '.join(f'第{l}层' for l in FULL)+' |'; P(hdr); P('|'+'---|'*(len(FULL)+2))
def enr(df,src):
    out=[]
    for l in FULL:
        w=df[f'ev{src}{l}']/df[f'seg{src}{l}']; u=df['uni_o' if src=='A' else 'uni_x']; out.append(float(np.exp(np.nanmean(np.log(np.clip(w,1e-6,None)/u)))))
    return out
for c in CL+['全部']:
    d=Dn if c=='全部' else Dn[Dn.clsA==c]
    P(f'| 本视频段，{c}：段路区份额 | {len(d)} | '+' | '.join(f'{d[f"segA{l}"].mean():.3f}' for l in FULL)+' |')
    P(f'| 本视频段，{c}：富集度 | {len(d)} | '+' | '.join(f'{e:.2f}' for e in enr(d,'A'))+' |')
P(f'| 别的视频段，全部：段路区份额 | {len(Dn)} | '+' | '.join(f'{Dn[f"segB{l}"].mean():.3f}' for l in FULL)+' |')
P(f'| 别的视频段，全部：富集度 | {len(Dn)} | '+' | '.join(f'{e:.2f}' for e in enr(Dn,'B'))+' |')
# own - other enrichment difference, 8-layer mean, per question log ratio
for src in 'AB':
    lr=np.mean([np.log(np.clip(Dn[f'ev{src}{l}']/Dn[f'seg{src}{l}'],1e-6,None)/Dn['uni_o' if src=='A' else 'uni_x']) for l in FULL],0)
    Dn=Dn.assign(**{f'lr{src}':lr})
t=boot(Dn.lrA-Dn.lrB,Dn.video); P(f'\n8 层平均 log 富集度：本视频 {Dn.lrA.mean():+.3f}（富集 {np.exp(Dn.lrA.mean()):.2f} 倍），别的视频 {Dn.lrB.mean():+.3f}（{np.exp(Dn.lrB.mean()):.2f} 倍）；本视频 − 别的视频 {fm(t)}（按视频自助）')
for c in CL:
    d=Dn[Dn.clsA==c]
    if len(d)>2: P(f'  {c}（{len(d)} 题）：本视频 log 富集 {d.lrA.mean():+.3f}，别的视频 {d.lrB.mean():+.3f}')
# per evidence-length bins
Dn=Dn.assign(evbin=pd.cut(Dn.uni_o,[0,0.02,0.05,0.15,0.5],labels=['<2%','2-5%','5-15%','15-50%']))
for b,d in Dn.groupby('evbin',observed=True): P(f'  证据占视频 {b}（{len(d)} 题）：本视频富集 {np.exp(d.lrA.mean()):.2f} 倍，别的视频 {np.exp(d.lrB.mean()):.2f} 倍；变对 {int((d.clsA=="变对").sum())}，变错 {int((d.clsA=="变错").sum())}')
# (2) detail-library share
P('\n### A2 读段后细节库份额减少多少（第 3/7/11/15 层有细节库）\n')
P('每格：底座 → 读本视频全部段（相对比例）；“稀释预测” = 1 − 段路区份额，即段条目只是在同一个 softmax 分母里加了一项、对原有各部分按同一比例压低时的比例。')
P('| 层 | 细节库 | 最近窗口 | 前缀 | 问题文字等其余 | 段路区份额 | 稀释预测（1−段份额） |'); P('|---|---|---|---|---|---|---|')
for l in FULL:
    def rr(nm): 
        a=D[f'{nm}0_{l}'].mean(); b=D[f'{nm}A_{l}'].mean(); return f'{a:.3f} → {b:.3f}（{b/a:.2f}）' if a>1e-6 else '—'
    P(f'| {l} | {rr("old")} | {rr("rec")} | {rr("pre")} | {rr("rest")} | {D[f"segA{l}"].mean():.3f} | {1-D[f"segA{l}"].mean():.2f} |')
D['old_drop']=np.mean([D[f'old0_{l}']-D[f'oldA_{l}'] for l in [3,7,11,15]],0)
D['old_rel']=np.mean([D[f'oldA_{l}']/D[f'old0_{l}'] for l in [3,7,11,15]],0)
D['seg_mean']=np.mean([D[f'segA{l}'] for l in FULL],0)
D['dm']=D.ma-D.mb
P('\n按题组（4 层平均）：')
for c in CL:
    d=D[D.clsA==c]; P(f'  {c}（{len(d)} 题）：细节库份额减少 {d.old_drop.mean():.4f}（底座 {np.mean([d[f"old0_{l}"].mean() for l in [3,7,11,15]]):.4f}，读段后保留比例 {d.old_rel.mean():.3f}），段路区 8 层平均份额 {d.seg_mean.mean():.3f}，分差变化 {d.dm.mean():+.3f}')
br=D[D.cb==1].copy(); br['wr']=(br.clsA=='变错').astype(float)
t1=boot(np.where(br.wr==1,br.old_drop,np.nan),br.video); t0=boot(np.where(br.wr==0,br.old_drop,np.nan),br.video)
P(f'  底座答对的 {len(br)} 题：变错题的细节库减少 {fm(t1)}，仍对题 {fm(t0)}')
br['q']=pd.qcut(br.old_drop,3,labels=['少','中','多'])
for b,d in br.groupby('q',observed=True): P(f'  底座答对题按细节库减少量三等分：{b}（{len(d)} 题，平均减少 {d.old_drop.mean():.4f}）变错 {int(d.wr.sum())} 题（{d.wr.mean():.3f}）')
br['qs']=pd.qcut(br.seg_mean,3,labels=['少','中','多'])
for b,d in br.groupby('qs',observed=True): P(f'  底座答对题按段路区份额三等分：{b}（{len(d)} 题，平均 {d.seg_mean.mean():.3f}）变错 {int(d.wr.sum())} 题（{d.wr.mean():.3f}）')
rho=spearmanr(D.old_drop,D.dm); rho2=spearmanr(D.seg_mean,D.dm)
P(f'  全部 314 题：细节库减少量与分差变化的 Spearman {rho.correlation:+.3f}（p={rho.pvalue:.3g}）；段路区份额与分差变化 {rho2.correlation:+.3f}（p={rho2.pvalue:.3g}）')
P(f'  本视频减别的视频，同一题段路区份额差（8 层平均）：{(D.seg_mean-np.mean([D[f"segB{l}"] for l in FULL],0)).mean():+.4f}')
# own vs other flip set overlap
sA=set(D.id[D.clsA=='变错']); sB=set(D.id[D.clsB=='变错']); tA=set(D.id[D.clsA=='变对']); tB=set(D.id[D.clsB=='变对'])
P(f'  变错题：本视频 {len(sA)}，别的视频 {len(sB)}，两者都变错 {len(sA&sB)}；变对题：本视频 {len(tA)}，别的视频 {len(tB)}，两者都变对 {len(tA&tB)}')
P('  变对/变错题按题型：'); 
for c in ['变对','变错']:
    P(f'    {c}：'+'，'.join(f'{k} {v}' for k,v in D[D.clsA==c].task.value_counts().items())+f'；证据中位 {D[D.clsA==c].evlen.median():.0f} 秒，题组 '+'，'.join(f'{k} {v}' for k,v in D[D.clsA==c].grp.value_counts().items()))
P(f'    全部题证据中位 {D.evlen.median():.0f} 秒')
# =================== r89 ===================
Q89,V89=rd('results/r89/v'); P('\n## B. ovo-89（段路区从细节库预算扣出；读全部段 vs 扣出后不读）\n')
P('| 段路区上限 | 不读段答对 | 读全部段答对 | 读别的视频段 | 读全部段 vs 不读：'+'/'.join(CL)+' | 细节库份额 底座→不读→读全部（4 层平均） | 段路区份额 8 层平均 | 变错题 / 都对题 细节库减少（读全部 vs 不读） |'); P('|---|---|---|---|---|---|---|---|')
R89=[]
for cap in ['1024','512','256']:
    rr=[]
    for x in Q89:
        cb=cm(x['lg']['base'],x['gt'])[0]; cn,mn=cm(x['lg'][f'{cap}_none'],x['gt']); ca,ma=cm(x['lg'][f'{cap}_all'],x['gt'])
        co=cm(x['lg'][f'{cap}_other'],x['gt'])[0] if f'{cap}_other' in x['lg'] else np.nan
        o0=np.mean([x['sh']['base'][j][1] for j in range(4)]); on=np.mean([x['sh'][f'{cap}_none'][j][1] for j in range(4)]); oa=np.mean([x['sh'][f'{cap}_all'][j][1] for j in range(4)])
        sg=np.mean([x['sh'][f'{cap}_all'][j][3] for j in range(8)])
        rr.append(dict(id=x['id'],video=x['video'],cap=cap,cb=cb,cn=cn,ca=ca,co=co,o0=o0,on=on,oa=oa,seg=sg,dm=ma-mn,cls=cls(cn,ca)))
    d=pd.DataFrame(rr); R89.append(d)
    dw=d[d.cls=='变错']; dr=d[d.cls=='都对']
    P(f'| {cap} | {d.cn.sum()} | {d.ca.sum()} | {"—" if d.co.isna().all() else int(d.co.sum())} | '+'/'.join(str(int((d.cls==c).sum())) for c in CL)+f' | {d.o0.mean():.4f}→{d.on.mean():.4f}→{d.oa.mean():.4f} | {d.seg.mean():.3f} | {(dw.on-dw.oa).mean():.4f} / {(dr.on-dr.oa).mean():.4f} |')
R89=pd.concat(R89); R89.to_csv(f'{OUT}/r89_perq.csv',index=False)
d=R89[R89.cap=='1024']; rho=spearmanr(d.on-d.oa,d.dm); P(f'\n1024 上限：细节库减少量与分差变化 Spearman {rho.correlation:+.3f}（p={rho.pvalue:.3g}）')
br=d[d.cn==1].copy(); br['wr']=(br.cls=='变错').astype(float); br['q']=pd.qcut(br.seg,3,labels=['少','中','多'])
for b,dd in br.groupby('q',observed=True): P(f'  不读段答对的题按段路区份额三等分：{b}（{len(dd)} 题，平均 {dd.seg.mean():.3f}）变错 {int(dd.wr.sum())}（{dd.wr.mean():.3f}）')
# =================== r91 ===================
Q91,V91=rd('results/r91/lvb/v'); P('\n## C. ovo-91 逐组注意力（段路区每层 512 条，51 组；隔离写法 64 组）\n')
CONDS=['A_side_untrained','A_side_trained','B_iso_untrained','B_iso_trained']
NM={'A_side_untrained':'从流状态旁路算，未训练投影','A_side_trained':'从流状态旁路算，训练后投影','B_iso_untrained':'孤立短上下文算，未训练投影','B_iso_trained':'孤立短上下文算，训练后投影'}
z83={}
rows=[]; bad=0; PV={}
for x in Q91:
    v=x['video']; nC=x['nC']; i=x['id']
    if v not in z83:
        z=np.load(f'results/r83/v/{v}.npz'); z83[v]=({int(u):k for k,u in enumerate(z['qids'])}, z['tq'].astype(np.float32))
    qm,tq=z83[v]; tqv=tq[qm[i]]; tqv=tqv/np.linalg.norm(tqv)
    for cond in CONDS:
        side=cond.startswith('A'); base='A_none' if side else 'B_none'
        cb,mb=cm(x['lg'][base],x['gt'])
        for src in ['own','other']:
            k=f'{cond}_{src}'; a=x['att'][k]
            T,G=groups(v,nC,src,51 if side else 64); evt=evt_of(T,i); evg=evg_of(G,evt)
            if evg!=a['ev_groups'] or len(G)!=a['G']: bad+=1
            c=np.array([len(g['m']) for g in G],float); Wg=np.stack([g['w']/np.linalg.norm(g['w']) for g in G]); sim=Wg@tqv
            pos=np.zeros(len(G),bool); pos[evg]=True
            ca,ma=cm(x['lg'][k],x['gt'])
            r=dict(id=i,video=v,task=x['task'],cond=cond,src=src,cb=cb,ca=ca,cls=cls(cb,ca),dm=ma-mb,G=len(G),uni=c[pos].sum()/c.sum(),uni_g=pos.mean(),**qinfo(i))
            for j,l in enumerate(FULL):
                m=np.array(a['groups'][j]); p=m/m.sum(); pt=p/c
                r[f'seg{l}']=a['mass'][j]; r[f'win{l}']=p[pos].sum(); r[f'auc{l}']=auc(p,pos); r[f'auct{l}']=auc(pt,pos)
                r[f'ent{l}']=float(-(p*np.log(p+1e-12)).sum()/np.log(len(p)))
                r[f'rsim{l}']=spearmanr(pt,sim).correlation; r[f'rpos{l}']=spearmanr(p,np.arange(len(p))).correlation; r[f'rcnt{l}']=spearmanr(p,c).correlation if c.std()>0 else np.nan
                PV[(k,i,j)]=(v,np.repeat(pt,c.astype(int))*1.0, pos)  # tile-level per-segment attention
            rows.append(r)
R=pd.DataFrame(rows); R.to_csv(f'{OUT}/r91_perq.csv',index=False)
P(f'重建分组核对：条件×题 {len(R)} 行中证据组或组数与转储不一致 {bad} 行')
P('\n### C1 组间分布（8 层平均；每格 本视频段 / 别的视频段）\n')
P('“证据组 AUC”：把各组按每段注意力（组份额 ÷ 组内段数）排序，证据组排在非证据组之前的概率，0.5 = 与内容无关。“与 WeMM 相似度的相关”：每段注意力与 WeMM 问题向量-段向量余弦的 Spearman。只统计均匀值 < 0.5 的题。')
P('| 写法 | 题数 | 段路区总份额 | 熵/log组数 | 证据组份额（占段路区）/ 均匀值 | 证据组 AUC | 与 WeMM 相似度的相关 | 与时间顺序的相关（正=偏向新段） | 与组内段数的相关 |'); P('|---|---|---|---|---|---|---|---|---|')
mean8=lambda d,p: np.nanmean(np.stack([d[f'{p}{l}'].values for l in FULL]),0)
for cond in CONDS:
    s={}
    for src in ['own','other']:
        d=R[(R.cond==cond)&(R.src==src)&(R.uni<0.5)]; s[src]=(len(d),mean8(d,'seg').mean(),mean8(d,'ent').mean(),mean8(d,'win').mean(),d.uni.mean(),np.nanmean(mean8(d,'auct')),np.nanmean(mean8(d,'rsim')),np.nanmean(mean8(d,'rpos')),np.nanmean(mean8(d,'rcnt')))
    o,t=s['own'],s['other']
    P(f'| {NM[cond]} | {o[0]} | {o[1]:.3f} / {t[1]:.3f} | {o[2]:.3f} / {t[2]:.3f} | {o[3]:.3f}/{o[4]:.3f} ; {t[3]:.3f}/{t[4]:.3f} | {o[5]:.3f} / {t[5]:.3f} | {o[6]:+.3f} / {t[6]:+.3f} | {o[7]:+.3f} / {t[7]:+.3f} | {o[8]:+.3f} / {t[8]:+.3f} |')
P('\n证据组 AUC 按层（本视频段 / 别的视频段），旁路未训练：')
for cond in CONDS:
    do=R[(R.cond==cond)&(R.src=='own')&(R.uni<0.5)]; dx=R[(R.cond==cond)&(R.src=='other')&(R.uni<0.5)]
    P(f'  {NM[cond]}：'+'，'.join(f'第{l}层 {do[f"auct{l}"].mean():.3f}/{dx[f"auct{l}"].mean():.3f}' for l in FULL))
    t=boot(np.nanmean(np.stack([do[f'auct{l}'].values for l in FULL]),0)-np.nanmean(np.stack([dx[f'auct{l}'].values for l in FULL]),0),do.video.values)
    t2=boot(np.nanmean(np.stack([do[f'auct{l}'].values for l in FULL]),0)-0.5,do.video.values)
    P(f'    8 层平均 AUC − 0.5：{fm(t2)}；本视频 − 别的视频：{fm(t)}')
# question specificity: residual after removing per-video mean pattern
P('\n### C2 注意力有多少是“这道题特有的”（每段注意力，按段展开）\n')
P('同视频不同题的分布相关 = 同一视频里任意两题在各段上的注意力分布的 Pearson 平均；同题本视频 vs 别的视频 = 同一道题读本视频段和读别的视频段（同一时间位置）时分布的相关。去掉共同成分后的证据 AUC = 每题分布减去同视频所有题的平均分布后，残差在证据段上的 AUC。')
P('| 写法 | 层 | 同视频不同题的相关 | 同题本视频 vs 别的视频的相关 | 去掉共同成分后证据 AUC：本视频 / 别的视频 | 题数 |'); P('|---|---|---|---|---|---|')
C2={}
for cond in CONDS:
    for j,l in enumerate(FULL):
        cc=[];ox=[];ao=[];ax=[]
        for v in sorted(set(R.video)):
            ids=sorted(set(R.id[(R.video==v)&(R.cond==cond)]))
            for src,acc in [('own',ao),('other',ax)]:
                M=np.stack([PV[(f'{cond}_{src}',i,j)][1] for i in ids]); mu=M.mean(0)
                if src=='own':
                    Cm=np.corrcoef(M); cc+=list(Cm[np.triu_indices(len(ids),1)])
                for qi,i in enumerate(ids):
                    uni=R[(R.id==i)&(R.cond==cond)&(R.src==src)].uni.values[0]
                    if uni>=0.5: continue
                    evt=evt_of(groups(v,QX_n[v] if False else None,None,None)[0],i) if False else None
                    T=GC[[k for k in GC if k[0]==v and k[2]==src and k[3]==(51 if cond.startswith('A') else 64)][0]][0]
                    pos=np.zeros(len(T),bool); pos[list(evt_of(T,i))]=True
                    acc.append(auc(M[qi]-mu,pos))
            for i in ids: ox.append(np.corrcoef(PV[(f'{cond}_own',i,j)][1],PV[(f'{cond}_other',i,j)][1])[0,1])
        C2[(cond,l)]=(np.mean(cc),np.mean(ox),np.nanmean(ao),np.nanmean(ax),len(ao))
        if l in (3,11,19,31) or True: P(f'| {NM[cond]} | {l} | {np.mean(cc):.3f} | {np.mean(ox):.3f} | {np.nanmean(ao):.3f} / {np.nanmean(ax):.3f} | {len(ao)} |')
# flips classes for r91 side conditions
P('\n### C3 按“读段后变对/变错/不变”分组（相对同一条流不读段；均匀值 < 0.5 的题；8 层平均）\n')
P('| 写法 | 题组 | 题数 | 段路区总份额 | 证据组份额/均匀值 | 证据组 AUC | 与 WeMM 相似度的相关 |'); P('|---|---|---|---|---|---|---|')
for cond in CONDS:
    for c in CL:
        d=R[(R.cond==cond)&(R.src=='own')&(R.cls==c)&(R.uni<0.5)]
        if len(d)==0: continue
        P(f'| {NM[cond]} | {c} | {len(d)} | {mean8(d,"seg").mean():.3f} | {mean8(d,"win").mean():.3f}/{d.uni.mean():.3f} | {np.nanmean(mean8(d,"auct")):.3f} | {np.nanmean(mean8(d,"rsim")):+.3f} |')
open(f'{OUT}/a94m_out.md','w').write('\n'.join(O)+'\n')
print('\n'.join(O))

