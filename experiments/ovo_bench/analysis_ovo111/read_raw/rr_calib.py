
import json, glob, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
out=[]
def run(items, reads, base, lab):
    # items: list of (unit, gt, {read: logits}); per-letter shift = mean over other units of centred (read - base) on 4-option questions
    units=sorted(set(u for u,_,_ in items)); res={}
    for rd in reads:
        cor=0; cor_raw=0
        for u in units:
            tr=[np.array(d[rd])-np.array(d[base]) for uu,g,d in items if uu!=u and len(d[rd])==4]
            sh=np.mean([t-t.mean() for t in tr],0)
            for uu,g,d in items:
                if uu!=u: continue
                lg=np.array(d[rd],float)
                if len(lg)==4: lg=lg-sh
                cor+=int(np.argmax(lg)==g); cor_raw+=int(np.argmax(d[rd])==g)
        res[rd]=(cor_raw,cor)
    out.append(f"{lab}: " + '；'.join(f"{rd} 原始 {a} → 去掉固定字母偏移后 {b}" for rd,(a,b) in res.items()))
V=[]
for f in sorted(glob.glob(f'{B}/results/r111/train/val_step150/*.jsonl')):
    for r in map(json.loads,open(f)):
        if r['kind']=='q': V.append(r)
for b in ('2048','8192'):
    for p in ('','del_'):
        items=[(q['target'],q['gt'],{k:q['lg'][f'{p}{k}_{b}'] for k in ('none','own','other')}) for q in V]
        run(items,('own','other'),'none',f'验证 {p or "keep_"}{b}')
QA={x['id']:x for x in map(json.loads,open(f'{B}/data/lvb_full_stream.jsonl'))}
for tag in ('r111/lvb','r107/lvb'):
    items=[]
    for f in glob.glob(f'{B}/results/{tag}/*.jsonl'):
        for r in map(json.loads,open(f)):
            if r['kind']=='q': items.append((r['video'] if 'video' in r else f,QA[r['id']]['gt'],r['lg']))
    run(items,('own','other'),'carved_none',f'LVBench {tag}')
    if tag=='r111/lvb': run(items,('masked_own','masked_other'),'masked_none',f'LVBench {tag} 遮掉细节库')
print('\n'.join(out)); open(f'{B}/analysis_ovo111/read_raw/rr_calib.md','w').write('\n'.join(out))

