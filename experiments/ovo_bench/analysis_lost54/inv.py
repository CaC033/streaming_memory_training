
import json,glob,os,collections,sys
OB="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
out=collections.OrderedDict()
dirs=sorted(d for d in os.listdir(OB+'results') if os.path.isdir(OB+'results/'+d) and 'smoke' not in d and 'unused' not in d)
for d in dirs:
    files=[f for f in glob.glob(OB+'results/'+d+'/**/*.jsonl',recursive=True) if os.path.isfile(f)]
    for f in files:
        bn=os.path.basename(f)
        pre=bn.rsplit('_p',1)[0] if '_p' in bn else bn
        pre=pre.replace('.jsonl','')
        if pre.endswith('_qwx'): pre=pre[:-4]
        if pre.endswith('_t') or '_t' in bn and bn.split('_t')[-1].split('.')[0].isdigit(): pre=pre
        try:
            fh=open(f,errors='ignore')
        except: continue
        for line in fh:
            if '"logits"' not in line: continue
            try: x=json.loads(line)
            except: continue
            if x.get('kind') not in (None,'q') or 'correct' not in x: continue
            tr=x.get('track')
            if tr not in (None,'lvbench'): continue
            if tr is None and x.get('task') and x.get('task') not in ('entity recognition','event understanding','key information retrieval','reasoning','summarization','temporal grounding'): continue
            key=(d,pre,str(x.get('cond')),str(x.get('reading')),str(x.get('M')),str(x.get('nogroup','')),str(x.get('redraw','')),str(x.get('score_kind','')),str(x.get('script','')))
            s=out.setdefault('|'.join(key),[0,0,set()])
            s[0]+=1; s[1]+=int(x['correct']); s[2].add(str(x['id']))
res=[(k,v[0],len(v[2]),round(v[1]/max(1,v[0]),4)) for k,v in out.items()]
json.dump(res,open(OB+'analysis_lost54/inventory.json','w'))
for r in res:
    if r[2]>=300: print(*r,sep='\t')

