
import json,csv,re,glob,numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
Q={}
for l in open(f'{B}/data/lvb_full_stream.jsonl'):
    x=json.loads(l); Q[int(x['id'])]=x
P=list(csv.DictReader(open(f'{B}/analysis_ideation15/pooled_perq.csv')))
d1=set(int(r['id']) for r in P if r['grp']=='D1')
for f in glob.glob(f'{B}/results/r44/v_*.jsonl'):
    for l in open(f):
        x=json.loads(l)
        if 'id' in x and x.get('grp')=='D1': d1.add(int(x['id']))
rt=set(int(r['id']) for r in P if r['grp']=='right')
pat=re.compile(r"\b(first|second|third|last|final|again|another time|next|previous|before|after|then|when|while|beginning|end of|later|earlier|times?|once|twice|\d+(st|nd|rd|th))\b|\b\d{1,2}:\d{2}\b",re.I)
ordp=re.compile(r"\b(first|second|third|last|final|again|next|previous|\d+(st|nd|rd|th)|once|twice)\b",re.I)
for nm,s in (('D1',d1),('right',rt)):
    qs=[Q[i] for i in s]; a=np.mean([bool(pat.search(q['question'])) for q in qs]); o=np.mean([bool(ordp.search(q['question'])) for q in qs])
    import collections; tc=collections.Counter(q['task'] for q in qs)
    print(nm,len(qs),'any temporal/anchor word %.3f'%a,'ordinal/repeat word %.3f'%o, dict(tc.most_common()))

