
import json,glob,collections,os
R='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results'
for sub,pat in [('lvb_s18','kf_p*.jsonl'),('r21','lvb_p*.jsonl'),('r22','lvb_p*.jsonl'),('r47','p*.jsonl')]:
    cnt=collections.Counter(); keys=set(); ex={}
    for f in glob.glob(f'{R}/{sub}/{pat}'):
        if not os.path.isfile(f): continue
        for l in open(f):
            try: d=json.loads(l)
            except: continue
            if d.get('kind')!='q': continue
            k=(d.get('reading'),d.get('track'),d.get('keep_ts'),d.get('script'))
            cnt[k]+=1; keys|=set(d.keys())
    print(sub, sorted(cnt.items(), key=lambda x:str(x)))
    print('  keys', sorted(keys))
