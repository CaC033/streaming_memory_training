"""ovo-153 analysis -> results/r153/an153_out.md. Video-MME (no subtitles), 900 videos / 2,700 MC, question at the video end, Qwen3.5-2B.
Rows: full KV (reference), 8K keep-newest (Brec), 8K random (Brand), 8K detail store (r0: best-version stream with the segment section carved out,
not read; equal bytes), best version (store + segments, T002 projector + ovo-145 LoRA, gate 0.2). Brec/Brand for 130 videos answered before the 8K
rows were added come from the fill pass (results/r153/vmme_b, same GPU type). Original option order; paired video-clustered bootstrap (10,000, seed 0)."""
import os, json,glob,collections,numpy as np
B=os.environ.get('SMT_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT') + '/experiments/ovo_bench/results'; OUT=[]; P=lambda *a: OUT.append(' '.join(str(x) for x in a))
Q={}; V={}
for f in glob.glob(B+'/r153/vmme/*.jsonl'):
    for l in open(f):
        x=json.loads(l)
        if x.get('kind')=='q': Q[x['id']]=x
        elif x.get('kind')=='video': V[x['video']]=x
NB=0
for f in glob.glob(B+'/r153/vmme_b/*.jsonl'):
    for l in open(f):
        x=json.loads(l)
        if x.get('kind')=='q': Q[x['id']]['lg'].update(x['lg']); NB+=1
R=[('full','全部 KV（不设上限，仅作参考）'),('Brec','8K：只留最新'),('Brand','8K：随机留'),('r0','8K：细节库'),('g0.2:X:P:own','8K：细节库 + 片段（最佳版本）')]
ids=sorted(Q); assert all(k+'@o0' in Q[i]['lg'] for i in ids for k,_ in R)
ok=lambda i,k:int(np.argmax(Q[i]['lg'][k+'@o0'][:Q[i]['n_opt']])==Q[i]['gt'])
M={k:np.array([ok(i,k) for i in ids]) for k,_ in R}; tr=np.array([Q[i]['track'] for i in ids]); vid=[Q[i]['video'] for i in ids]
def boot(d,sel):
    vv=[vid[j] for j in np.where(sel)[0]]; dd=d[sel]; u=sorted(set(vv)); ix=collections.defaultdict(list)
    for j,w in enumerate(vv): ix[w].append(j)
    S=np.array([dd[ix[w]].sum() for w in u]); b=S[np.random.default_rng(0).integers(0,len(u),(10000,len(u)))].sum(1)
    return f'{int(dd.sum()):+d} [{np.percentile(b,2.5):+.0f}, {np.percentile(b,97.5):+.0f}]'
P(f'# ovo-153 汇总（an153.py 输出）：Video-MME（不加字幕），8K 同预算对照\n'); P(f'题数 {len(ids)}；视频 {len(V)}；补跑 8K 两行的题 {NB}；GPU：'+'、'.join(f'{g} {n}' for g,n in collections.Counter(x['gpu'].replace('NVIDIA ','') for x in V.values()).items())+'\n')
for name,sel in (('全部（短 + 中 + 长）',np.ones(len(ids),bool)),('长（30–60 分钟）',tr=='long'),('中（4–15 分钟）',tr=='medium'),('短（2 分钟以内）',tr=='short')):
    P(f'## {name}：{sel.sum()} 题\n'); P('| 读法 | 答对 | 准确率 | 对细节库 [95% 区间] |'); P('|---|---|---|---|')
    for k,lab in R: P(f'| {lab} | {M[k][sel].sum()} | {100*M[k][sel].mean():.2f}% | {"–" if k=="r0" else boot(M[k]-M["r0"],sel)} |')
    P('')
P(f'单视频计时合计 {sum(x["total"] for x in V.values())/3600:.2f} 小时（不含补跑）')
open(B+'/r153/an153_out.md','w').write('\n'.join(OUT)+'\n'); print('\n'.join(OUT))
