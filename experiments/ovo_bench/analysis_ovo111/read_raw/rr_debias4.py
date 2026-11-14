
import json, glob, os, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=f'{B}/analysis_ovo111/read_raw'
QA={x['id']:x for x in map(json.loads,open(f'{B}/data/lvb_full_stream.jsonl'))}
RUNS=[('ovo-104','r104/lvb_warm'),('ovo-106','r106/lvb'),('ovo-107','r107/lvb'),('ovo-111','r111/lvb')]
READS=[('carved_none','不读（划出片段预算）',None),('own','读本视频','carved_none'),('other','读别的视频','carved_none'),
       ('masked_none','遮掉细节库·不读',None),('masked_own','遮掉细节库·读本视频','masked_none'),('masked_other','遮掉细节库·读别的视频','masked_none')]
cen=lambda a: a-a.mean()
rng=np.random.default_rng(0)
def load(tag):
    it=[]
    for f in sorted(glob.glob(f'{B}/results/{tag}/*.jsonl')):
        u=os.path.basename(f)[:-6]
        for r in map(json.loads,open(f)):
            if r['kind']!='q': continue
            x=QA[r['id']]; L=[len(o) for o in x['options']]; g=x['gt']
            it.append(dict(u=u,gt=g,longest=int(L[g]==max(L)),tie=int(L.count(max(L))>1),lg={k:np.array(v,float) for k,v in r['lg'].items()}))
    return it
def correct(it, rd, ref, mode):
    # mode raw / a: subtract LOO mean centred (rd - ref) (ref=None -> unchanged) / b: subtract LOO mean centred rd (own letter prior)
    us=sorted(set(q['u'] for q in it)); out=np.zeros(len(it),int)
    for u in us:
        tr=[q for q in it if q['u']!=u]
        if mode=='a' and ref is not None: sh=np.mean([cen(q['lg'][rd]-q['lg'][ref]) for q in tr],0)
        elif mode=='b': sh=np.mean([cen(q['lg'][rd]) for q in tr],0)
        else: sh=np.zeros(4)
        for i,q in enumerate(it):
            if q['u']==u: out[i]=int(np.argmax(q['lg'][rd]-sh)==q['gt'])
    return out
def bootdiff(it,a,b,n=5000):
    us=sorted(set(q['u'] for q in it)); idx={u:[i for i,q in enumerate(it) if q['u']==u] for u in us}
    d=a-b; per=np.array([d[idx[u]].sum() for u in us]); s=[per[rng.integers(0,len(us),len(us))].sum() for _ in range(n)]
    return f"{per.sum():+d} [{np.percentile(s,2.5):+.0f}, {np.percentile(s,97.5):+.0f}]"
P=[]; p=P.append
p('# LVBench 314 题：读片段收益去掉固定字母偏移前后（四次实验并列）\n')
p('做法：每个读法的固定字母偏移按“留一个视频在外”估计（用其余 19 个视频的题平均），再从被留出视频的字母分数里减掉。')
p('- 去偏移 a（同上一轮）：读片段的读法只减去它相对对应不读读法多出的固定偏移（读本视频 / 别的视频 相对“不读”，遮掉细节库的读法相对“遮掉细节库·不读”）；不读读法不变。')
p('- 去偏移 b：每个读法（包括不读）都减去自己的固定字母偏好，即两边都不带字母先验再比。\n')
ALL={}
for name,tag in RUNS:
    it=load(tag); ALL[name]=it
    R={}
    for rd,lab,ref in READS:
        R[rd]={m:correct(it,rd,ref,m) for m in ('raw','a','b')}
    ALL[name+'_R']=R
p('## 表 1 答对数（原始 / 去偏移 a / 去偏移 b）\n')
p('| 读法 | '+' | '.join(n for n,_ in RUNS)+' |'); p('|---|'+'---|'*len(RUNS))
for rd,lab,ref in READS:
    p(f'| {lab} | '+' | '.join(f"{ALL[n+'_R'][rd]['raw'].sum()} / {ALL[n+'_R'][rd]['a'].sum()} / {ALL[n+'_R'][rd]['b'].sum()}" for n,_ in RUNS)+' |')
p('\n## 表 2 读片段 − 不读（题数差，95% 按视频自助 5000 次）\n')
p('| 比较 | 去偏移 | '+' | '.join(n for n,_ in RUNS)+' |'); p('|---|---|'+'---|'*len(RUNS))
for (x,y,lab) in (('own','carved_none','读本视频 − 不读'),('other','carved_none','读别的视频 − 不读'),('own','other','读本视频 − 读别的视频'),('masked_own','masked_none','遮掉细节库：读本视频 − 不读'),('masked_own','masked_other','遮掉细节库：读本视频 − 读别的视频')):
    for m,ml in (('raw','原始'),('a','a'),('b','b')):
        p(f'| {lab} | {ml} | '+' | '.join(bootdiff(ALL[n],ALL[n+'_R'][x][m],ALL[n+'_R'][y][m]) for n,_ in RUNS)+' |')
it0=ALL['ovo-111']; lo=np.array([q['longest'] for q in it0]); ti=np.array([q['tie'] for q in it0])
p(f"\n## 表 3 按正确答案是否为最长选项分组（按字符数；并列最长也算“是”）\n\n正确答案是最长选项 {lo.sum()} 题（其中最长并列 {int((lo&ti).sum())} 题），不是 {(1-lo).sum()} 题；按正确字母（A/B/C/D）在“是”组：{[int(((lo==1)&(np.array([q['gt'] for q in it0])==k)).sum()) for k in range(4)]}，“不是”组：{[int(((lo==0)&(np.array([q['gt'] for q in it0])==k)).sum()) for k in range(4)]}\n")
p('| 实验 | 组 | 不读 原始/a/b | 读本视频 原始/a/b | 读别的视频 原始/a/b | 只给问题 原始 | 读本视频−不读 原始 / a / b |'); p('|---|---|---|---|---|---|---|')
for n,_ in RUNS:
    R=ALL[n+'_R']; it=ALL[n]
    qo=np.array([int(np.argmax(q['lg']['qonly'])==q['gt']) for q in it])
    for g,gl in ((1,'是最长'),(0,'不是最长')):
        m=lo==g
        f=lambda rd: '/'.join(str(R[rd][k][m].sum()) for k in ('raw','a','b'))
        p(f"| {n} | {gl}（{m.sum()}） | {f('carved_none')} | {f('own')} | {f('other')} | {qo[m].sum()} | " + ' / '.join(f"{(R['own'][k][m]-R['carved_none'][k][m]).sum():+d}" for k in ('raw','a','b'))+' |')
# fixed letter shift magnitude per run
p('\n## 表 4 读本视频相对不读的固定字母偏移（中心化后 A / B / C / D 的平均分数变化，全部 314 题）\n')
p('| 实验 | 读本视频 − 不读 | 读别的视频 − 不读 | 不读自身的字母偏好 |'); p('|---|---|---|---|')
for n,_ in RUNS:
    it=ALL[n]; f=lambda a,b: ' / '.join(f"{v:+.2f}" for v in np.mean([cen(q['lg'][a]-(q['lg'][b] if b else 0)) for q in it],0))
    p(f"| {n} | {f('own','carved_none')} | {f('other','carved_none')} | {f('carved_none',None)} |")
open(f'{OD}/rr_debias4_out.md','w').write('\n'.join(P)); print('\n'.join(P))

