
import json, glob, os, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=f'{B}/analysis_ovo111/mechanism_repr'
FULL=[3,7,11,15,19,23]; rng=np.random.default_rng(112); L=[]; P=L.append; OUT={}
def boot(vals, grp, n=4000):
    vals=np.asarray(vals,float); grp=np.asarray(grp); u=sorted(set(grp)); ix=[np.where(grp==v)[0] for v in u]
    bs=[vals[np.concatenate([ix[j] for j in rng.integers(0,len(u),len(u))])].mean() for _ in range(n)]
    lo,hi=np.percentile(bs,[2.5,97.5]); return f'{vals.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]'
def cen(x): x=np.asarray(x,float); return x-x.mean()
def marg(x,gt): x=np.asarray(x,float); return x[gt]-np.delete(x,gt).mean()
def decomp(base, reads, gts, vid, title):
    """base: list of centred base logits; reads: dict name->list of logits (raw); split each change into global letter bias + sharpening (alpha*base) + rest."""
    P(f'### {title}')
    n=len(base); C0=[cen(b) for b in base]; idx4=[i for i in range(n) if len(C0[i])==4]
    P('| 读法 | 改变量平方和（每题） | 全局字母偏置占比 | 放大原有偏好（每题一个倍数）占比 | 剩余占比 | 全局放大倍数 | 正确选项相对分变化：合计 / 偏置部分 / 放大部分 / 剩余部分 | 答对数：基线 / 读后 / 只加偏置 / 只加剩余 |')
    P('|---|---|---|---|---|---|---|---|')
    res={}
    for k,R in reads.items():
        D=[cen(np.asarray(r,float))-c for r,c in zip(R,C0)]
        mu=np.mean([D[i] for i in idx4],0); Db=[(mu if len(d)==4 else np.zeros_like(d)) for d in D]
        D1=[d-b for d,b in zip(D,Db)]
        al=[np.dot(d,c)/max(np.dot(c,c),1e-9) for d,c in zip(D1,C0)]; Ds=[a*c for a,c in zip(al,C0)]; Dr=[d-s for d,s in zip(D1,Ds)]
        tot=sum((d**2).sum() for d in D); fb=sum((b**2).sum() for b in Db)/tot; fs=sum((s**2).sum() for s in Ds)/tot; fr=sum((r**2).sum() for r in Dr)/tot
        aglob=sum(np.dot(d,c) for d,c in zip(D1,C0))/sum(np.dot(c,c) for c in C0)
        m=lambda X: np.array([marg(x,g) for x,g in zip(X,gts)])
        acc=lambda X: int(sum(int(np.argmax(c+x)==g) for c,x,g in zip(C0,X,gts)))
        P(f'| {k} | {np.mean([(d**2).sum() for d in D]):.3f} | {fb:.2f} | {fs:.2f} | {fr:.2f} | {aglob:+.3f} | {m(D).mean():+.3f} / {m(Db).mean():+.3f} / {m(Ds).mean():+.3f} / {m(Dr).mean():+.3f} | {acc([0*c for c in C0])} / {acc(D)} / {acc(Db)} / {acc([d-b for d,b in zip(D,Db)])} |')
        res[k]=dict(Dr=Dr,mr=m(Dr),ms=m(Ds),mb=m(Db),fb=fb,fs=fs,fr=fr,aglob=aglob,mu=mu.tolist())
    P(f"- 本视频读法的全局字母偏置向量（4 选项题）：{np.round(res[list(reads)[0]]['mu'],3).tolist()}")
    ks=list(reads)
    if len(ks)>1:
        a,b=ks[0],ks[1]; Ra=res[a]['Dr']; Rb=res[b]['Dr']; tr=sum((x**2).sum() for x in Ra)
        P(f"- 去掉偏置和放大后，{a} 的剩余部分里 {b} 能解释 {1-sum(((x-y)**2).sum() for x,y in zip(Ra,Rb))/tr:.2f}；剩余部分正确选项相对分 {a} − {b}：{boot(res[a]['mr']-res[b]['mr'],vid)}；放大部分 {a} − {b}：{boot(res[a]['ms']-res[b]['ms'],vid)}")
    return res
# ---- VideoMarathon validation, step 150
rows=[json.loads(l) for f in sorted(glob.glob(f'{B}/results/r111/train/diag_step150/*.jsonl')) for l in open(f)]; Q=[r for r in rows if r['kind']=='q']; vid=np.array([r['target'] for r in Q]); gts=[r['gt'] for r in Q]
P(f'# A 选项分数改变量的三部分：所有题共同的字母偏置 / 每题按原有偏好放大 / 剩余（验证 250 题第 150 步；LVBench 314 题）')
for bud in ('2048','8192'):
    for pre,nm in (('','保留'),('del_','删除证据段细节')):
        base=[r['lg'][f'{pre}none_{bud}'] for r in Q]
        res=decomp(base,{k:[r['lg'][f'{pre}{k}_{bud}'] for r in Q] for k in ('own','other','mean','zero')},gts,vid,f'验证 {int(bud)//1024}K，{nm}（基线 = 不读片段）')
        OUT[f'vm_{bud}_{pre}']={k:dict(fb=v['fb'],fs=v['fs'],fr=v['fr'],aglob=v['aglob'],mr=float(v['mr'].mean()),ms=float(v['ms'].mean()),mb=float(v['mb'].mean())) for k,v in res.items()}
        # hard subset: question-only wrong and none wrong
        qo=np.array([np.argmax(r['lg']['qonly'])==r['gt'] for r in Q]); rn=np.array([np.argmax(r['lg'][f'{pre}none_{bud}'])==r['gt'] for r in Q]); hm=(~qo)&(~rn)
        P(f"- 难题（只给问题答错且不读片段也答错，{hm.sum()} 题）剩余部分正确选项相对分：本视频 {res['own']['mr'][hm].mean():+.3f}，别的视频 {res['other']['mr'][hm].mean():+.3f}，平均段 {res['mean']['mr'][hm].mean():+.3f}；本视频 − 别的视频 {boot(res['own']['mr'][hm]-res['other']['mr'][hm],vid[hm])}")
gtd={i:sum(1 for r in Q if r['gt']==i and len(r['lg']['none_2048'])==4) for i in range(4)}; P(f'- 验证集 4 选项题正确答案分布 A/B/C/D：{gtd}')
# ---- LVBench r111 and history
for tag,d in (('ovo-111',f'{B}/results/r111/lvb'),('ovo-107',f'{B}/results/r107/lvb'),('ovo-106',f'{B}/results/r106/lvb'),('ovo-104',f'{B}/results/r104/lvb_warm')):
    if not os.path.isdir(d): P(f'- {tag}: 目录不存在'); continue
    R=[json.loads(l) for f in sorted(glob.glob(f'{d}/*.jsonl')) for l in open(f)]; R=[r for r in R if r.get('kind')=='q']
    ks=R[0]['lg'].keys(); bk='carved_none' if 'carved_none' in ks else None
    if bk is None or 'own' not in ks: P(f'- {tag}: 键 {list(ks)}'); continue
    reads={k:[r['lg'][k] for r in R] for k in ('own','other') if k in ks}
    res=decomp([r['lg'][bk] for r in R],reads,[r['gt'] for r in R],np.array([r['video'] for r in R]),f'LVBench {tag}（{len(R)} 题，基线 = 划出片段预算不读片段）')
    OUT[f'lvb_{tag}']={k:dict(fb=v['fb'],fs=v['fs'],fr=v['fr'],aglob=v['aglob'],mu=v['mu'],mr=float(v['mr'].mean()),ms=float(v['ms'].mean()),mb=float(v['mb'].mean())) for k,v in res.items()}
    if 'masked_own' in ks and tag=='ovo-111':
        decomp([r['lg']['masked_none'] for r in R],{k:[r['lg'][k] for r in R] for k in ('masked_own','masked_other')},[r['gt'] for r in R],np.array([r['video'] for r in R]),f'LVBench {tag} 遮掉细节库（基线 = 遮掉细节库不读片段）')
    if tag=='ovo-111':
        gtl={i:sum(1 for r in R if r['gt']==i) for i in range(4)}; P(f'- LVBench 正确答案分布 A/B/C/D：{gtl}')
# ---- LVBench question-specific selection: p_q(ev_q) vs other questions of the same video at the same slots
QALL={x['id']:x for x in map(json.loads,open(f'{B}/data/lvb_full_stream.jsonl'))}
gates=None; S=[]
for f in sorted(glob.glob(f'{B}/results/r111/lvb/*.att.npz')):
    z=np.load(f); tl=z['tiles']; gf,gl=z['groups_first'],z['groups_last']; G=len(gf); gates=z['gates']; po=z['grp_own'][...,:G].astype(float); px=z['grp_other'][...,:G].astype(float)
    EG=[]
    for q in z['qids']:
        x=QALL[int(q)]; ea,eb=float(x['ev_a']),float(x['ev_b']); hit=(tl[:,0]<=eb)&(tl[:,1]>ea)
        if not hit.any(): hit=np.zeros(len(tl),bool); hit[int(np.argmin(np.abs(tl.mean(1)-(ea+eb)/2)))]=True
        EG.append(np.array([hit[gf[k]:gl[k]+1].any() for k in range(G)]))
    nq=len(EG)
    for i in range(nq):
        if nq<2: continue
        own_i=po[i][...,EG[i]].sum(-1); oth=np.mean([po[j][...,EG[i]].sum(-1) for j in range(nq) if j!=i],0)
        S.append(dict(v=os.path.basename(f)[:-8], r=own_i/oth, rx=px[i][...,EG[i]].sum(-1)/np.mean([px[j][...,EG[i]].sum(-1) for j in range(nq) if j!=i],0), absev=own_i, last=po[i][...,-1], last5=po[i][...,-5:].sum(-1), uni=EG[i].sum()/G))
w=np.abs(gates)/np.abs(gates).sum(); vv=np.array([s['v'] for s in S])
lr=np.array([(np.log(s['r'])*w).sum() for s in S]); lrx=np.array([(np.log(s['rx'])*w).sum() for s in S])
P('# B LVBench：同一视频的片段区，问题自己对证据组的注意力 / 同视频其他题对同一证据组的注意力（log 比，|g| 加权；0 = 问题不按自己挑证据）')
P(f'- 本视频段 {boot(lr,vv)}；别的视频段 {boot(lrx,vv)}（{len(S)} 题）')
perl=[np.mean([np.log(s['r'][l]).mean() for s in S]) for l in range(6)]; P('- 各层（头平均 log 比）：'+'，'.join(f'第 {li} 层 {x:+.3f}' for li,x in zip(FULL,perl)))
OUT['lvb_qsel']=dict(own=float(lr.mean()),other=float(lrx.mean()),perlayer=perl)
ev=np.array([(s['absev']*w).sum() for s in S]); la=np.array([(s['last']*w).sum() for s in S]); l5=np.array([(s['last5']*w).sum() for s in S]); un=np.array([s['uni'] for s in S])
P(f'- 按 |g| 加权，门控路径注意力：证据组 {ev.mean():.3f}（均匀 {un.mean():.3f}），最后一组 {la.mean():.3f}（均匀 0.020），最后 5 组 {l5.mean():.3f}（均匀 0.098）')
json.dump(OUT,open(f'{OD}/a111m2_out.json','w'),indent=1); open(f'{OD}/a111m2_out.md','w').write('\n'.join(L)+'\n'); print('\n'.join(L))

