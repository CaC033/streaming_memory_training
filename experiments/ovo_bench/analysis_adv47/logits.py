
import json,glob,os,gzip,base64
R='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results'
out={}
want={('s18','main'),('s18','rec'),('r47','b'),('r47','b_rec'),('r21','main'),('r21','notime'),('s18','other')}
for sub,pat in [('s18','lvb_s18/kf_p*.jsonl'),('r47','r47/p*.jsonl'),('r21','r21/lvb_p*.jsonl')]:
    for f in sorted(glob.glob(f'{R}/{pat}')):
        for l in open(f):
            d=json.loads(l)
            if d.get('kind')!='q' or (sub,d['reading']) not in want: continue
            if sub!='r47' and d.get('track')!='lvbench': continue
            out.setdefault(sub+':'+d['reading'],{}).setdefault(str(d['id']),d['logits'])
s=base64.b64encode(gzip.compress(json.dumps(out).encode())).decode()
open('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_adv47/logits.b64','w').write(s); print(len(s))
