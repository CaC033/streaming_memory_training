
import json,glob,collections
OB="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
for lab,pat,flt in [('nogroup','results/lvb_abl/**/*.jsonl',dict(cond='store',reading='main')),('r22','results/r22/lvb_p*.jsonl',dict(cond='store',reading='main')),('s18','results/lvb_s18/**/*.jsonl',dict(cond='store',reading='main'))]:
    rows=collections.defaultdict(list); files=collections.Counter()
    for f in sorted(g for g in glob.glob(OB+pat,recursive=True) if __import__("os").path.isfile(g)):
        for line in open(f,errors='ignore'):
            try: x=json.loads(line)
            except: continue
            if x.get('kind') not in (None,'q') or 'logits' not in x: continue
            if any(x.get(k)!=v for k,v in flt.items()) or x.get('M')!=8192 or x.get('score_kind')!='use': continue
            if x.get('track') not in (None,'lvbench'): continue
            rows[str(x['id'])].append((f.split('results/')[1],x['correct'],x.get('nogroup'))); files[f.split('results/')[1]]+=1
    dup={i:v for i,v in rows.items() if len(v)>1}
    print(lab,len(rows),'dup ids',len(dup),'files',dict(files))
    for i in ['779','2605','4322']: print('  ',i,rows.get(i))

