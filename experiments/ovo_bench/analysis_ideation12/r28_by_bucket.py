
import json, glob, os, collections, numpy as np
np.random.seed(0)
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
rows={r['id']:r for r in json.load(open(E+'/analysis_ideation12/err_rows.json'))}
def cat(r):
    if r['A']==1: return 'A_right'
    if r['stable']==0: return '0'
    if r['F']==1:
        if r['nb'] is None: return '1?'
        return '1a' if r['nb']==0 else ('1b' if r['B']==1 else '1c')
    if r['EV'] is None: return '2?'
    return '2a' if r['EV']==1 else '2b'
D=collections.defaultdict(dict)
for f in [p for p in glob.glob(E+'/results/r28/**/*.jsonl', recursive=True) if os.path.isfile(p)]:
    for line in open(f):
        try: x=json.loads(line)
        except: continue
        if 'correct' not in x: continue
        D[x.get('reading') or x.get('arm')][x['id']]=x
print({k:len(v) for k,v in D.items()})
arms=list(D)
ids=set.intersection(*[set(v) for v in D.values()])
byc=collections.defaultdict(list)
for i in ids: byc[cat(rows[i])].append(i)
print({k:len(v) for k,v in byc.items()})
for k in ['2a','2b','1c','A_right']:
    ii=byc.get(k,[])
    if not ii: continue
    print(k, len(ii), {a: round(100*np.mean([D[a][i]['correct'] for i in ii]),1) for a in arms})

