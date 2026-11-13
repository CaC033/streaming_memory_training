
import json,glob,ast,gzip,os
def P(x):
    return ast.literal_eval(x) if isinstance(x,str) else x
out={}
dirs={'r86':'results/r86/v','r88':'results/r88/v','r89':'results/r89/v','r93':'results/r93/v','r91':'results/r91/lvb/v'}
for g in glob.glob('results/r90/lvb_m*/v'): dirs['r90_'+g.split('/')[2]]=g
for k,d in dirs.items():
    rows=[]
    for f in sorted(glob.glob(d+'/*.jsonl')):
        for l in open(f):
            r=json.loads(l)
            if r.get('kind')!='q': continue
            o={kk:r.get(kk) for kk in ['id','video','task','gt','ev','nC']}
            for kk in ['lg','sh','ev_share']:
                if kk in r and r[kk] is not None: o[kk]=P(r[kk])
            if 'sel' in r and r['sel'] is not None:
                s=P(r['sel']); o['sel']=s
            o['_keys']=[kk for kk in r.keys()]
            rows.append(o)
    out[k]=rows
json.dump(out,gzip.open('analysis_ovo94/devil/perq.json.gz','wt'))
print({k:len(v) for k,v in out.items()})

