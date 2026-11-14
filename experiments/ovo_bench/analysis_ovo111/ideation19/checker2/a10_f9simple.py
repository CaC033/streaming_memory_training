
import pickle, numpy as np
from transformers import AutoTokenizer
OD='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/checker2'
F=pickle.load(open(OD+'/feat.pkl','rb')); V=F['val']; L=F['lvb']
tok=AutoTokenizer.from_pretrained('/data/gpfs/projects/punim2888/models/Qwen3.5-2B')
rng=np.random.default_rng(0)
def boot(diff, cl, n=2000):
    cl=np.asarray(cl); u=np.unique(cl); idx={c:np.where(cl==c)[0] for c in u}; s=[]
    for _ in range(n): pick=rng.choice(u,len(u)); s.append(sum(diff[idx[c]].sum() for c in pick))
    return np.percentile(s,[2.5,97.5]).round().astype(int).tolist()
cen=lambda v: np.array(v)-np.mean(v)
ntk=lambda opts: np.array([len(tok(' '+o,add_special_tokens=False)['input_ids']) for o in opts],float)
def setup(src,isval):
    R=[]
    for q,d in src.items():
        R.append(dict(gt=d['gt'],cl=d['stem'] if isval else d['video'],N=np.array(d['lg']['none_2048' if isval else 'carved_none']),O=np.array(d['lg']['own_2048' if isval else 'own']),
                      X=np.array(d['lg']['other_2048' if isval else 'other']),co=cen(d['cos_own_all']),cx=cen(d['cos_oth_all']),nt=cen(ntk(d['options']))))
    return R
RV=setup(V,True); RL=setup(L,False)
acc=lambda R,fn: np.array([int(np.argmax(fn(r))==r['gt']) for r in R])
# choose lambda for late fusion on val (none + lam*20*cos_all), apply to LVB
best=max([(acc(RV,lambda r,l=l: r['N']+l*20*r['co']).sum(),l) for l in (0,0.1,0.2,0.3,0.5,0.75,1,1.5,2,3)]); lam=best[1]
bl=max([(acc(RV,lambda r,b_=b_: r['O']-b_*r['nt']).sum(),b_) for b_ in (0,0.1,0.2,0.3,0.4,0.5,0.6,0.8)]); beta=bl[1]
print('chosen on val: late-fusion lambda',lam,'(val',best[0],') ; length shift beta',beta,'(val',bl[0],')')
for nm,R in (('VAL',RV),('LVB',RL)):
    base=acc(R,lambda r: r['N']); own=acc(R,lambda r: r['O']); cl=[r['cl'] for r in R]
    d2=(base==1)&(own==0)
    rows=[('no read',lambda r: r['N']),('own read',lambda r: r['O']),('other read',lambda r: r['X']),
          ('no read + WeMM best-group cos (own)',lambda r: r['N']+lam*20*r['co']),('no read + WeMM best-group cos (other video)',lambda r: r['N']+lam*20*r['cx']),
          ('own read + WeMM best-group cos (own)',lambda r: r['O']+lam*20*r['co']),
          ('own read - beta*ntok',lambda r: r['O']-beta*r['nt']),('other read - beta*ntok',lambda r: r['X']-beta*r['nt'])]
    print(f'{nm}: n={len(R)}, no-read right & own-read wrong: {d2.sum()}')
    for rn,fn in rows:
        a=acc(R,fn); print(f'  {rn:44s} {a.sum():4d} | -no read {(a-base).sum():+d} {boot(a-base,cl)} | -own {(a-own).sum():+d} {boot(a-own,cl)} | on read-hurt set {a[d2].sum()}')

