
"""ideation19 premise B, task 2: is the segment-path attention (last prompt token) content-addressed?
Per LVBench question (20 videos, 314 q), per layer (head-averaged within-section distribution) and all layers:
 Spearman over groups between attention and WeMM cosine sim(text, group mean vector), text = question / correct option / max over options /
 discriminative (correct - mean wrong). Own read vs own sims; controls: other read (same slots, other video's segments) vs own sims (position confound)
 and other read vs other sims (content-following inside the other read). Residual version: log attention minus the video's mean over its questions
 (removes the slot template), sims minus the video's mean over questions. Evidence-group margin = log share(best evidence group) - log share(best other group).
 Bootstrap over videos 5,000."""
import os, sys, json, glob, numpy as np
from scipy.stats import spearmanr, rankdata
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; AD=f'{B}/'+sys.argv[1]; TAG=sys.argv[2]
rng=np.random.default_rng(19); nrm=lambda x: x/np.linalg.norm(x,axis=-1,keepdims=True)
QALL={x['id']:x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
VALL=json.load(open(f'{B}/data/qsel51.json'))['videos']
def other_of(v):
    if TAG=='r111':
        row=[json.loads(l) for l in open(f'{AD}/{v}.jsonl')][-1]; return row['other']
    return json.load(open(f'{AD}/{v}.json'))['other']
files=sorted(glob.glob(f'{AD}/*.att.npz')) if TAG=='r111' else sorted(f for f in glob.glob(f'{AD}/*.npz'))
Q=[]
for f in files:
    v=os.path.basename(f).replace('.att.npz','').replace('.npz',''); z=np.load(f); w=np.load(f'{B}/results/r101/r83v/v/{v}.npz')
    u=other_of(v); assert u==VALL[(VALL.index(v)+1)%len(VALL)], (v,u)
    tl=z['tiles']; gf,gl=z['groups_first'],z['groups_last']; G=len(gf); T=w['tile'].astype(np.float32); nT=len(T)
    zu=np.load(f'{B}/results/r101/r83v/v/{u}.npz'); Tx=zu['tile'].astype(np.float32)[np.arange(nT)%len(zu['tile'])]
    gvo=nrm(np.stack([T[gf[g]:gl[g]+1].mean(0) for g in range(G)])); gvx=nrm(np.stack([Tx[gf[g]:gl[g]+1].mean(0) for g in range(G)]))
    wq={int(q):i for i,q in enumerate(w['qids'])}
    for i,q in enumerate(z['qids']):
        q=int(q); x=QALL[q]; ea,eb=float(x['ev_a']),float(x['ev_b']); gt=int(x['gt'])
        hit=(tl[:,0]<=eb)&(tl[:,1]>ea); bad = (not hit.any()) or (eb<ea)
        if not hit.any(): hit=np.zeros(len(tl),bool); hit[int(np.argmin(np.abs(tl.mean(1)-(ea+eb)/2)))]=True
        eg=np.array([hit[gf[g]:gl[g]+1].any() for g in range(G)])
        tq=nrm(w['tq'][wq[q]].astype(np.float32)); O=nrm(w['tqo'][wq[q]].astype(np.float32)); wr=[k for k in range(4) if k!=gt]
        S={}
        for nm,gv in (('own',gvo),('oth',gvx)):
            so=gv@O.T
            S[nm]=dict(q=gv@tq, gt=so[:,gt], mx=so.max(1), disc=so[:,gt]-so[:,wr].mean(1))
        ao=z['grp_own'][i]; ax=z['grp_other'][i]   # (L,H,G)
        wd=lambda a: a/np.clip(a.sum(-1,keepdims=True),1e-12,None)
        Q.append(dict(v=v,q=q,G=G,eg=eg,bad=bad,S=S,ao=wd(ao).mean(1),ax=wd(ax).mean(1),aoh=wd(ao),axh=wd(ax),gt_top_ev=int(np.argmax(S['own']['gt'])) if True else 0))
nQ=len(Q); NL=Q[0]['ao'].shape[0]; vids=sorted({q['v'] for q in Q}); VI=np.array([vids.index(q['v']) for q in Q]); LAY=[3,7,11,15,19,23]
IXB=rng.integers(0,len(vids),(5000,len(vids)))
def boot(vals, mask=None):
    m=np.ones(nQ,bool) if mask is None else mask; vals=np.asarray(vals,float)
    s=np.array([np.nansum(vals[(VI==k)&m]) for k in range(len(vids))]); n=np.array([((VI==k)&m&~np.isnan(vals)).sum() for k in range(len(vids))])
    bs=s[IXB].sum(1)/np.maximum(1,n[IXB].sum(1)); lo,hi=np.percentile(bs,[2.5,97.5]); return s.sum()/max(1,n.sum()),lo,hi
fmt=lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'
sp=lambda a,b: spearmanr(a,b)[0]
# residuals: per video, mean over its questions of log attention (slot template) and of sims
for q in Q: q['lao']=np.log(np.clip(q['ao'],1e-12,None)); q['lax']=np.log(np.clip(q['ax'],1e-12,None))
for v in vids:
    ix=[j for j in range(nQ) if Q[j]['v']==v]
    mo=np.mean([Q[j]['lao'] for j in ix],0); mx=np.mean([Q[j]['lax'] for j in ix],0)
    ms={nm:{k:np.mean([Q[j]['S'][nm][k] for j in ix],0) for k in ('q','gt','mx','disc')} for nm in ('own','oth')}
    for j in ix:
        Q[j]['rao']=Q[j]['lao']-mo; Q[j]['rax']=Q[j]['lax']-mx; Q[j]['RS']={nm:{k:Q[j]['S'][nm][k]-ms[nm][k] for k in ms[nm]} for nm in ms}
print(f'# 任务 2（{TAG}）：段区注意力是否按内容寻址（{len(vids)} 个视频，{nQ} 题；题内 Spearman，按视频自助 5,000 次）\n')
print('平均组数', round(np.mean([q['G'] for q in Q]),1), '；每题证据组数', round(np.mean([q['eg'].sum() for q in Q]),2), '；证据区间缺失或倒置的题', sum(q['bad'] for q in Q), '（下面的证据组分析排除这些题）')
pos=np.array([sp(np.arange(q['G']), q['S']['own']['gt']) for q in Q]); print('参照：WeMM sim(正确选项, 组) 与组序号的题内 Spearman', fmt(boot(pos)))
pos2=np.array([sp(np.arange(q['G']), q['ao'].mean(0)) for q in Q]); print('参照：本视频读法注意力（全部层平均）与组序号的题内 Spearman', fmt(boot(pos2)))
print()
for kind,lab in (('raw','原始注意力'),('res','去掉本视频槽位模板后（log 注意力与 sim 都减去同视频各题平均）')):
    print(f'## {lab}\n'); print('| 层 | 文字 | 本视频读 × 本视频 sim | 别的视频读 × 本视频 sim（位置对照） | 别的视频读 × 别的视频 sim | 本视频读 − 别的视频读（都对本视频 sim） |'); print('|---|---|---|---|---|---|')
    for j in list(range(NL))+['all']:
        for k,kl in (('q','问题'),('gt','正确选项'),('mx','选项最大'),('disc','正确−错误平均')):
            def A(q,key):
                a = (q['rao'] if key=='o' else q['rax']) if kind=='res' else (q['ao'] if key=='o' else q['ax'])
                return a.mean(0) if j=='all' else a[j]
            SS=(lambda q,nm: q['RS'][nm][k]) if kind=='res' else (lambda q,nm: q['S'][nm][k])
            a1=np.array([sp(A(q,'o'),SS(q,'own')) for q in Q]); a2=np.array([sp(A(q,'x'),SS(q,'own')) for q in Q]); a3=np.array([sp(A(q,'x'),SS(q,'oth')) for q in Q])
            print(f"| {LAY[j] if j!='all' else '全部层平均'} | {kl} | {fmt(boot(a1))} | {fmt(boot(a2))} | {fmt(boot(a3))} | {fmt(boot(a1-a2))} |")
    print()
# evidence group margin
ok=np.array([not q['bad'] for q in Q])
print('## 证据组的注意力对数值差：log(最好证据组份额) − log(最好非证据组份额)（>0 = 证据组排第一）\n')
print('| 层 | 本视频读：平均差 | 证据组排第一的题比例 | 别的视频读同位置：平均差 | 排第一比例 | 差的差（本视频 − 别的视频） | 随机水平（证据组数/组数，排第一的期望） | WeMM：证据组里 sim(正确选项) 最高组排第一的比例 |'); print('|---|---|---|---|---|---|---|---|')
def marg(a,eg): la=np.log(np.clip(a,1e-12,None)); return la[eg].max()-la[~eg].max()
wem=np.array([float(q['eg'][int(np.argmax(q['S']['own']['gt']))]) for q in Q])
for j in list(range(NL))+['all']:
    mo=np.array([marg(q['ao'].mean(0) if j=='all' else q['ao'][j], q['eg']) if not q['bad'] and (~q['eg']).any() else np.nan for q in Q])
    mx=np.array([marg(q['ax'].mean(0) if j=='all' else q['ax'][j], q['eg']) if not q['bad'] and (~q['eg']).any() else np.nan for q in Q])
    ru=np.array([q['eg'].sum()/q['G'] if not q['bad'] else np.nan for q in Q])
    print(f"| {LAY[j] if j!='all' else '全部层平均'} | {fmt(boot(mo))} | {fmt(boot((mo>0).astype(float)*np.where(np.isnan(mo),np.nan,1)))} | {fmt(boot(mx))} | {fmt(boot((mx>0).astype(float)*np.where(np.isnan(mx),np.nan,1)))} | {fmt(boot(mo-mx))} | {np.nanmean(ru):.3f} | {np.mean(wem[ok]):.3f} |")
# per head: max over heads of the content correlation (residual, correct option), own vs other
print('\n## 逐头（去模板后，正确选项 sim）：题内 Spearman 平均，本视频读 / 别的视频读（都对本视频 sim）\n')
print('| 层 | '+' | '.join(f'头{h}' for h in range(8))+' |'); print('|---|'+'---|'*8)
mxh=[]
for j in range(NL):
    cells=[]
    for h in range(8):
        lo_=lambda q,key: np.log(np.clip((q['aoh'] if key=='o' else q['axh'])[j,h],1e-12,None))
        # template per video per head
        r1=[];r2=[]
        for v in vids:
            ix=[t for t in range(nQ) if Q[t]['v']==v]; mo=np.mean([lo_(Q[t],'o') for t in ix],0); mx_=np.mean([lo_(Q[t],'x') for t in ix],0)
            for t in ix: r1.append(sp(lo_(Q[t],'o')-mo,Q[t]['RS']['own']['gt'])); r2.append(sp(lo_(Q[t],'x')-mx_,Q[t]['RS']['own']['gt']))
        cells.append(f'{np.nanmean(r1):+.3f}/{np.nanmean(r2):+.3f}'); mxh.append((np.nanmean(r1)-np.nanmean(r2),LAY[j],h))
    print(f'| {LAY[j]} | '+' | '.join(cells)+' |')
mxh.sort(); print('\n本视频 − 别的视频 最大的 3 个头：', [(round(a,3),l,h) for a,l,h in mxh[-3:]], '；最小的 3 个：', [(round(a,3),l,h) for a,l,h in mxh[:3]], '（48 个头里取极值，有选择偏差）')

