
import json,glob,os,collections,numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
R=B+'/results/r111/train'; OUT=B+'/analysis_ovo111/stats_design'
L=[]
def P(*a): L.append(' '.join(str(x) for x in a))
dirs=['val_step0','val_step50','val_step100','val_step150','diag_step100','diag_step150']
D={d:{} for d in dirs}
for d in dirs:
    for f in sorted(glob.glob(f'{R}/{d}/*.jsonl')):
        s=os.path.basename(f)[:-6]
        for line in open(f):
            r=json.loads(line)
            if r['kind']=='q': D[d][(s,r['id'])]=r
ref=D['val_step150']; keys=sorted(ref)
byid=collections.defaultdict(list)
for k in keys: byid[k[1]].append(k)
ids=sorted(byid)
# preferred copy: the stream where the question's video is the target; else first
pref={i:next((k for k in byid[i] if ref[k]['is_target']==1),byid[i][0]) for i in ids}
stem={i:ref[pref[i]]['stem'] for i in ids}; stems=sorted(set(stem.values())); cl=np.array([stems.index(stem[i]) for i in ids]); NS=len(stems)
ndup=sum(len(byid[i])>1 for i in ids)
P(f'题号 {len(ids)}（出现在 2 条以上流里的 {ndup} 个）；聚类单位 = 问题所属视频，共 {NS} 个视频；每视频题数 中位 {np.median(np.bincount(cl)):.0f}，最多 {np.bincount(cl).max()}')
rng=np.random.default_rng(11); W=rng.multinomial(NS,[1/NS]*NS,size=5000)
def cor(d,k,rd): x=D[d][k]['lg'][rd]; return int(np.argmax(x)==D[d][k]['gt'])
def per_copy(fn):
    # fn(k)->value; returns preferred-copy vector, min-sum, max-sum
    v=np.array([fn(pref[i]) for i in ids],float)
    lo=sum(min(fn(k) for k in byid[i]) for i in ids); hi=sum(max(fn(k) for k in byid[i]) for i in ids)
    return v,lo,hi
def est(fn, dec=False):
    v,lo,hi=per_copy(fn); b=W@np.bincount(cl,weights=v,minlength=NS); o=v.sum(); a,z=np.percentile(b,[2.5,97.5])
    s='+' if dec else ''
    rg='' if lo==hi else f'（取法 {lo:{s}.0f}～{hi:{s}.0f}）'
    if dec: return f'{o:+.0f} [{a:+.0f}, {z:+.0f}]{rg}'
    return f'{o:.0f}{rg}'
P('\n## 表 1 答对数（209 道去重题；括号内为重复题取不同副本时的范围）')
P('| 步 | 预算 | 证据段细节 | 不读 | 本视频 | 别的视频 | 诊断作业：不读 / 本视频 / 别的视频 / 平均段 |'); P('|---|---|---|---|---|---|---|')
P2=[]; P2.append('| 步 | 预算 | 证据段细节 | 本视频 − 不读 | 别的视频 − 不读 | 本视频 − 别的视频 | 本视频 − 平均段（诊断作业）| 难题数 | 难题：本视频 − 别的视频 | 难题数（诊断）| 难题：本视频 − 平均段（诊断）|'); P2.append('|---|---|---|---|---|---|---|---|---|---|---|')
for st in ('0','50','100','150'):
    v=f'val_step{st}'; dg=f'diag_step{st}' if st in ('100','150') else None
    for bud in ('2048','8192'):
        for pre,lab in (('','不删'),('del_','删证据段')):
            n=lambda d,x: (lambda k: cor(d,k,f'{pre}{x}_{bud}'))
            dg_s='—'
            if dg: dg_s=' / '.join(est(n(dg,x)) for x in ('none','own','other','mean'))
            P(f'| {st} | {bud[0]}K | {lab} | {est(n(v,"none"))} | {est(n(v,"own"))} | {est(n(v,"other"))} | {dg_s} |')
            dif=lambda d,x,y: (lambda k: cor(d,k,f'{pre}{x}_{bud}')-cor(d,k,f'{pre}{y}_{bud}'))
            hard=lambda d: (lambda k: int(cor(d,k,'qonly')==0 and cor(d,k,f'{pre}none_{bud}')==0))
            hd=lambda d,x,y: (lambda k: hard(d)(k)*dif(d,x,y)(k))
            om=est(dif(dg,'own','mean'),True) if dg else '—'
            hm=est(hd(dg,'own','mean'),True) if dg else '—'; hn2=est(hard(dg)) if dg else '—'
            P2.append(f'| {st} | {bud[0]}K | {lab} | {est(dif(v,"own","none"),True)} | {est(dif(v,"other","none"),True)} | {est(dif(v,"own","other"),True)} | {om} | {est(hard(v))} | {est(hd(v,"own","other"),True)} | {hn2} | {hm} |')
P('\n## 表 2 配对差（多答对几题，[95% 按问题视频聚类自助 5000 次]；括号内为取法范围）')
L.extend(P2)
# ---------- LVBench ----------
QA={x['id']:x for x in map(json.loads,open(B+'/data/lvb_full_stream.jsonl'))}
LG={}; V={}
for rn,d in (('r111',B+'/results/r111/lvb'),('r107',B+'/results/r107/lvb')):
    LG[rn]={}
    for f in sorted(glob.glob(d+'/*.jsonl')):
        for line in open(f):
            r=json.loads(line)
            if r['kind']=='q': LG[rn][r['id']]=r
            elif rn=='r111': V[r['video']]=r
lk=sorted(LG['r111']); miss=[i for i in lk if i not in QA]
ev_end=np.array([max(float(QA[i]['ev_a']),float(QA[i]['ev_b'])) for i in lk]); ev_st=np.array([min(float(QA[i]['ev_a']),float(QA[i]['ev_b'])) for i in lk])
vid=np.array([LG['r111'][i]['video'] for i in lk]); assert all(QA[i]['video_rel']==LG['r111'][i]['video'] for i in lk)
early=ev_end<=51*30
P(f'\n## 表 3 LVBench：证据结束时刻 ≤ 1530 秒（前 51 个 30 秒段）的题')
P(f'证据时间文件：data/lvb_full_stream.jsonl 字段 ev_a / ev_b（秒）；314 题中找不到的 {len(miss)} 题。视频长度 nC（秒）范围 {min(v["nC"] for v in V.values())}–{max(v["nC"] for v in V.values())}。')
P(f'符合条件：{early.sum()} 题，来自 {len(set(vid[early]))} 个视频（全部 20 个视频）；每视频题数 {sorted(collections.Counter(vid[early]).values(),reverse=True)}')
P(f'证据结束时刻分位（全部 314 题）：{np.percentile(ev_end,[10,25,50,75,90]).round(0).tolist()}；≤ 25 分钟的题按题型：{dict(collections.Counter(LG["r111"][i]["task"] for i,e in zip(lk,early) if e))}')
def c(rn,rd): return np.array([int(np.argmax(LG[rn][i]['lg'][rd])==LG[rn][i]['gt']) for i in lk])
vids=sorted(set(vid)); vi=np.array([vids.index(x) for x in vid]); Wv=np.random.default_rng(12).multinomial(20,[1/20]*20,size=5000)
def bd(x,m):
    x=np.asarray(x,float)*m; b=Wv@np.bincount(vi,weights=x,minlength=20); a,z=np.percentile(b,[2.5,97.5]); return f'{x.sum():+.0f} [{a:+.0f}, {z:+.0f}]'
P('| 作业 | 子集 | 题数 | 只给问题 | 划出预算不读 | 本视频 | 别的视频 | 本视频 − 别的视频 | 本视频 − 不读 | 难题数 | 难题：本视频 − 别的视频 |'); P('|---|---|---|---|---|---|---|---|---|---|---|')
for rn in ('r111','r107'):
    q,n,o,t=c(rn,'qonly'),c(rn,'carved_none'),c(rn,'own'),c(rn,'other'); H=(q==0)&(n==0)
    for lab,m in (('证据 ≤ 1530 秒',early),('证据 > 1530 秒',~early),('全部',np.ones(len(lk),bool))):
        P(f'| {rn} | {lab} | {m.sum()} | {q[m].sum()} | {n[m].sum()} | {o[m].sum()} | {t[m].sum()} | {bd(o-t,m)} | {bd(o-n,m)} | {(H&m).sum()} | {bd(o-t,H&m)} |')
open(OUT+'/dedup_video_out.md','w').write('\n'.join(L)+'\n'); print('ok')

