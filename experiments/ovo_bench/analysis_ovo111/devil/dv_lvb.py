
import json, glob, numpy as np, collections, csv
from math import comb
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R=f'{B}/results/r111/train'
def signp(a,b):
    n=a+b; k=min(a,b); return 1.0 if n==0 else min(1.0,2*sum(comb(n,j) for j in range(k+1))/2**n)
QF={x['id']:x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
def load(d):
    rows=[json.loads(l) for f in sorted(glob.glob(f'{d}/*.jsonl')) for l in open(f)]
    return {(r.get('target',r.get('video')),r['id']):r for r in rows if r['kind']=='q'}
V=load(f'{R}/val_step150'); G=load(f'{R}/diag_step150'); ids=sorted(V)
rt=lambda Q,i,k: int(np.argmax(Q[i]['lg'][k])==Q[i]['gt'])
def longest(op,j): L=[len(o) for o in op]; return L[j]==max(L)
print('## VideoMarathon validation: split by whether the correct option is (one of) the longest')
gl=np.array([longest(QF[i[1]]['options'],QF[i[1]]['gt']) for i in ids])
for k,Q in (('qonly',V),('none_2048',V),('own_2048',V),('other_2048',V),('mean_2048',G),('zero_2048',G),('none_8192',V),('own_8192',V),('other_8192',V),('del_none_2048',V),('del_own_2048',V),('del_other_2048',V)):
    r=np.array([rt(Q,i,k) for i in ids]); pl=np.array([longest(QF[i[1]]['options'],int(np.argmax(Q[i]['lg'][k]))) for i in ids])
    print(f'  {k}: right where gt longest {r[gl].sum()}/{gl.sum()}, where gt not longest {r[~gl].sum()}/{(~gl).sum()}, picks a longest option {pl.sum()}')
for a,b,Q1,Q2 in (('none_2048','own_2048',V,V),('none_2048','other_2048',V,V),('none_8192','own_8192',V,V),('none_8192','other_8192',V,V),('del_none_2048','del_own_2048',V,V)):
    x=np.array([rt(Q1,i,a) for i in ids]); y=np.array([rt(Q2,i,b) for i in ids])
    for nm,m in (('gt longest',gl),('gt not longest',~gl)):
        f=int(((x==0)&(y==1)&m).sum()); br=int(((x==1)&(y==0)&m).sum()); print(f'  {b} vs {a} [{nm}]: fixed {f}, broken {br}, net {f-br:+d}, p={signp(f,br):.3f}')
# training data gt-longest rate
TR=json.load(open(f'{B}/data/vmt/streams_train_askall.json'))+json.load(open(f'{B}/data/vmt/streams_train_extra.json'))
tq=[q['id'] for s in TR for q in s['qs'] if q['fmt']=='mc']
print('training mc question rows',len(tq),'gt is a longest option',sum(longest(QF[q]['options'],QF[q]['gt']) for q in tq), 'n options', collections.Counter(len(QF[q]['options']) for q in tq))
print('\n## LVBench (r111/lvb, 314 q)')
QL={x['id']:x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
print('LVBench meta keys', list(next(iter(QL.values())).keys()))
L=load(f'{B}/results/r111/lvb'); L7=load(f'{B}/results/r107/lvb'); lid=sorted(L)
def opts(q):
    x=QL[q]; 
    for k in ('options','candidates','choices'):
        if k in x: return x[k]
    return None
o0=opts(lid[0][1]); print('example options', o0)
glv=np.array([longest(opts(i[1]),L[i]['gt']) for i in lid]); print('LVBench gt is a longest option',int(glv.sum()),'/',len(lid))
for k in ('qonly','base','carved_none','own','other','masked_none','masked_own','masked_other'):
    r=np.array([rt(L,i,k) for i in lid]); pl=np.array([longest(opts(i[1]),int(np.argmax(L[i]['lg'][k]))) for i in lid])
    print(f'  {k}: right {r.sum()} (gt longest {r[glv].sum()}/{glv.sum()}, not {r[~glv].sum()}/{(~glv).sum()}), picks a longest option {pl.sum()}')
# r108 per-question WeMM ranking at the evidence (position known), 30-s segments merged as in the section
P={}
for r in csv.DictReader(open(f'{B}/results/r108/a108_perq.csv')):
    if r['set']=='lvb': P[(r['vid'],int(r['qid']),r['storage'])]=r
miss=sum((i[0],i[1],'30s_merged') not in P for i in lid); print('r108 rows missing for lvb q (30s_merged):',miss)
for st in ('30s_merged','30s'):
    Kown=np.array([float(P[(i[0],i[1],st)]['K_own']) for i in lid]); Koth=np.array([float(P[(i[0],i[1],st)]['K_other']) for i in lid])
    print(f' storage {st}: WeMM position-known right own {int(Kown.sum())} other {int(Koth.sum())}')
    for nm,m in (('WeMM own right & other wrong',(Kown==1)&(Koth==0)),('WeMM own right',Kown==1),('WeMM own wrong',Kown==0)):
        for pre in ('','masked_'):
            o=np.array([rt(L,i,pre+'own') for i in lid]); x=np.array([rt(L,i,pre+'other') for i in lid]); n=np.array([rt(L,i,pre+('none' if pre else 'carved_none')) for i in lid])
            a=int(((o==1)&(x==0)&m).sum()); c=int(((o==0)&(x==1)&m).sum())
            print(f'   [{nm}] n={int(m.sum())} {pre or "full "}read: none {n[m].sum()} own {o[m].sum()} other {x[m].sum()} | own-only {a} other-only {c} p={signp(a,c):.2f}')
# where the detail store already answers
o=np.array([rt(L,i,'own') for i in lid]); x=np.array([rt(L,i,'other') for i in lid]); n=np.array([rt(L,i,'carved_none') for i in lid]); mn=np.array([rt(L,i,'masked_none') for i in lid]); qo=np.array([rt(L,i,'qonly') for i in lid])
Kown=np.array([float(P[(i[0],i[1],'30s_merged')]['K_own']) for i in lid])
for nm,m in (('hard: qonly wrong & carved_none wrong',(qo==0)&(n==0)),('hard & WeMM own right',(qo==0)&(n==0)&(Kown==1)),('carved_none right',n==1)):
    a=int(((o==1)&(x==0)&m).sum()); c=int(((o==0)&(x==1)&m).sum()); print(f'  LVB {nm}: n={int(m.sum())} own {o[m].sum()} other {x[m].sum()} own-only {a} other-only {c}')
print('  LVB task types', collections.Counter(L[i]['task'] for i in lid))
for t in sorted(set(L[i]['task'] for i in lid)):
    m=np.array([L[i]['task']==t for i in lid]); print('   ',t,'n',m.sum(),'none',n[m].sum(),'own',o[m].sum(),'other',x[m].sum(),'WeMM own right',int(Kown[m].sum()))

