
import json, glob, os, collections, random, numpy as np
random.seed(0); np.random.seed(0)
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
rows={r['id']:r for r in json.load(open(E+'/analysis_ideation12/err_rows.json'))}
def cat(r):
    if r['A']==1: return 'A_right'
    if r['stable']==0: return '0'
    if r['F']==1: return '1'
    if r['EV'] is None: return '2?'
    return '2a' if r['EV']==1 else '2b'
D=collections.defaultdict(dict)
for f in [p for p in glob.glob(E+'/results/lvb_abl/**/*.jsonl', recursive=True) if os.path.isfile(p)]:
    for line in open(f):
        try: x=json.loads(line)
        except: continue
        if x.get('kind')!='q' or x.get('M')!=8192 or x.get('score_kind')!='use' or x.get('cond')!='store': continue
        D[x['reading']][x['id']]=x
ids=sorted(set(D['main'])&set(D['other_store'])&set(D['no_store']))
z=lambda d: np.array(d['logits'],float)-max(d['logits'])
gt={i:D['main'][i]['gt'] for i in ids}; vid={i:D['main'][i]['video'] for i in ids}
def acc(fn, ii): return np.mean([int(np.argmax(fn(i))==gt[i]) for i in ii])
lams=[0,0.25,0.5,0.75,1.0]
for ref in ['other_store','no_store']:
    for lam in lams:
        fn=lambda i,l=lam,r=ref: z(D['main'][i])-l*(z(D[r][i])-0)
        line=f'{ref} lam {lam}: all {100*acc(fn,ids):.1f}'
        for c in ['2a','2b','1','A_right']:
            ii=[i for i in ids if cat(rows[i])==c]; line+=f' | {c} {100*acc(fn,ii):.1f} (n={len(ii)})'
        print(line)
# cross-fitted over videos for other_store
videos=sorted(set(vid.values())); res=[]
for s in range(20):
    random.shuffle(videos); h=len(videos)//2
    for A,B in [(videos[:h],videos[h:]),(videos[h:],videos[:h])]:
        iA=[i for i in ids if vid[i] in A]; iB=[i for i in ids if vid[i] in B]
        best=max(lams,key=lambda l: acc(lambda i: z(D['main'][i])-l*z(D['other_store'][i]), iA))
        res.append(100*(acc(lambda i: z(D['main'][i])-best*z(D['other_store'][i]), iB)-acc(lambda i: z(D['main'][i]), iB)))
print('cross-fitted gain other_store contrast', round(np.mean(res),2), 'range', round(min(res),2), round(max(res),2))

