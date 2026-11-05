
import json,glob,os,collections,gzip
OB="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
dirs=['lvb_main','lvb_topup','lvb_abl','lvb16k','lvb_sem','lvb_unfreeze','r22','lvb_s18','lvb_stateswap']
T=collections.defaultdict(dict); meta={}
for d in dirs:
    for f in glob.glob(OB+'results/'+d+'/**/*.jsonl',recursive=True):
        if os.path.isdir(f): continue
        pre=os.path.basename(f).rsplit('_p',1)[0] if '_p' in os.path.basename(f) else os.path.basename(f)
        if pre.endswith('_qwx.jsonl'): pre=pre[:-10]
        if pre.endswith('.jsonl'): pre=pre[:-6]
        if 'smoke' in f: continue
        for line in open(f,errors='ignore'):
            try: x=json.loads(line)
            except: continue
            if x.get('kind') not in (None,'q') or 'logits' not in x or 'correct' not in x: continue
            if x.get('track') not in (None,'lvbench'): continue
            key='|'.join([d,pre,str(x.get('cond')),str(x.get('reading')),str(x.get('score_kind')),str(x.get('M')),'ng'+str(x.get('nogroup','')),'rd'+str(x.get('redraw','')),str(x.get('variant',''))])
            lg=json.loads(x['logits']) if isinstance(x['logits'],str) else x['logits']
            gt=int(x['gt']); 
            mg=lg[gt]-max(v for j,v in enumerate(lg) if j!=gt)
            rec=[int(x['correct']),int(x['pred']),round(mg,4)]
            if x.get('reading')=='boost_oracle': rec+= [x.get('n_boost'),x.get('mass'),x.get('mass_ref'),x.get('hit')]
            T[key][str(x['id'])]=rec
            if str(x['id']) not in meta: meta[str(x['id'])]=dict(video=x.get('video'),realtime=x.get('realtime'),full_tokens=x.get('full_tokens'))
Q={}
for line in open(OB+'data/lvb_full_stream.jsonl'):
    d=json.loads(line); Q[str(d['id'])]={k:d.get(k) for k in ('ev_a','ev_b','duration','video_rel','video','task','time_reference')}
print(len(T),'keys'); 
for k in sorted(T): print(k,len(T[k]))
json.dump(dict(T=T,meta=meta,Q=Q),gzip.open(OB+'analysis_lost/varT.json.gz','wt'))
print(os.path.getsize(OB+'analysis_lost/varT.json.gz'))

