
import json,glob,os,gzip,base64
R='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results'
out={}
for sub,pat in [('s18','lvb_s18/kf_p*.jsonl'),('r21','r21/lvb_p*.jsonl'),('r22','r22/lvb_p*.jsonl'),('r47','r47/p*.jsonl')]:
    for f in sorted(glob.glob(f'{R}/{pat}')):
        if not os.path.isfile(f): continue
        for l in open(f):
            try: d=json.loads(l)
            except: continue
            if d.get('kind')!='q': continue
            if sub!='r47' and d.get('track')!='lvbench': continue
            lg=d['logits']; g=d['gt']; m=lg[g]-max(x for i,x in enumerate(lg) if i!=g)
            k=f"{sub}:{d['reading']}"
            out.setdefault(k,{})
            if str(d['id']) in out[k]: continue
            row=[int(d['correct']),round(m,4),d.get('pred'),d.get('n_text')]
            if sub=='r47' and d['reading']=='a_rec': row.append(d.get('rec_lines'))
            if sub=='s18' and d['reading'].startswith('other'): row.append(d.get('src_video'))
            out[k][str(d['id'])]=row
recs={}
for f in glob.glob(f'{R}/lvb_s18/rec/*.json'):
    d=json.load(open(f)); recs[d['video']]={'record':d['record'],'events':d.get('events'),'n_merge':d.get('n_merge'),'record_tok':d.get('record_tok')}
s=base64.b64encode(gzip.compress(json.dumps({'q':out,'recs':recs}).encode())).decode()
open('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_adv47/pack.b64','w').write(s)
print(len(s), {k:len(v) for k,v in out.items()})
