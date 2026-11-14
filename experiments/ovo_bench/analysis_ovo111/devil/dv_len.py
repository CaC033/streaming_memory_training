
import json, glob, numpy as np, collections
from math import comb
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R=f'{B}/results/r111/train'
def signp(a,b):
    n=a+b; k=min(a,b); return 1.0 if n==0 else min(1.0,2*sum(comb(n,j) for j in range(k+1))/2**n)
QF={x['id']:x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}; QL={x['id']:x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
def load(d):
    rows=[json.loads(l) for f in sorted(glob.glob(f'{d}/*.jsonl')) for l in open(f)]
    return {(r.get('target',r.get('video')),r['id']):r for r in rows if r['kind']=='q'}
def isl(op): L=[len(o) for o in op]; return np.array([l==max(L) for l in L])
def shift_stats(Q,ids,ops,a,b,tag):
    """per question: centred logit change (b - a); mean change on longest options minus mean on the others; split by gt longest; and on gt-not-longest wrong-under-b, share picking a longest option a vs b"""
    out={True:[],False:[]}; wl={'a':0,'b':0,'n':0}
    for i in ids:
        op=ops(i); m=isl(op); g=Q[i]['gt']
        if m.all() or len(op)!=len(Q[i]['lg'][a]): continue
        la=np.array(Q[i]['lg'][a]); lb=np.array(Q[i]['lg'][b]); d=(lb-lb.mean())-(la-la.mean())
        # exclude gt from both sides so content toward gt does not enter
        mm=m.copy(); oth=~m; mm[g]=False; oth[g]=False
        if mm.any() and oth.any(): out[bool(m[g])].append(d[mm].mean()-d[oth].mean())
        if not m[g]:
            wl['n']+=1; wl['a']+=int(m[int(np.argmax(la))]); wl['b']+=int(m[int(np.argmax(lb))])
    s=lambda v: f'{np.mean(v):+.3f} (n={len(v)}, share>0 {np.mean(np.array(v)>0):.2f})' if v else 'n/a'
    print(f'  {tag} {b} vs {a}: change on longest non-gt options minus other non-gt options: gt longest {s(out[True])}; gt not longest {s(out[False])} | gt-not-longest q: picks a longest option {wl["a"]} -> {wl["b"]} of {wl["n"]}')
V=load(f'{R}/val_step150'); G=load(f'{R}/diag_step150'); ids=sorted(V); opv=lambda i: QF[i[1]]['options']
print('## centred logit change toward longest options that are NOT the correct answer')
for a,b in (('none_2048','own_2048'),('none_2048','other_2048'),('none_8192','own_8192'),('none_8192','other_8192')): shift_stats(V,ids,opv,a,b,'VM val150')
for a,b in (('none_2048','mean_2048'),('none_2048','zero_2048')): shift_stats(G,ids,opv,a,b,'VM diag150')
V0=load(f'{R}/val_step0'); 
if V0: shift_stats(V0,sorted(V0),opv,'none_2048','own_2048','VM val_step0')
for d in ('val_step50','val_step100'):
    Q=load(f'{R}/{d}'); shift_stats(Q,sorted(Q),opv,'none_2048','own_2048','VM '+d)
opl=lambda i: QL[i[1]]['options']
for nm,d in (('r111','results/r111/lvb'),('r110','results/r110/lvb'),('r107','results/r107/lvb'),('r106','results/r106/lvb'),('r104','results/r104/lvb_warm')):
    if not glob.glob(f'{B}/{d}/*.jsonl'): print(' missing',d); continue
    L=load(f'{B}/{d}'); lid=sorted(L); ks=list(L[lid[0]]['lg'].keys()); nonek='carved_none' if 'carved_none' in ks else 'none'
    gl=np.array([isl(opl(i))[L[i]['gt']] for i in lid]); rt=lambda k: np.array([int(np.argmax(L[i]['lg'][k])==L[i]['gt']) for i in lid])
    n=rt(nonek); line=[]
    for k in ('own','other','masked_own','masked_other'):
        if k not in ks: continue
        base=n if not k.startswith('masked') else rt('masked_none'); r=rt(k)
        f1=int(((base==0)&(r==1)&gl).sum()); b1=int(((base==1)&(r==0)&gl).sum()); f2=int(((base==0)&(r==1)&~gl).sum()); b2=int(((base==1)&(r==0)&~gl).sum())
        line.append(f'{k}: gt-longest net {f1-b1:+d} ({f1}/{b1}, p={signp(f1,b1):.3f}), gt-not-longest net {f2-b2:+d} ({f2}/{b2}, p={signp(f2,b2):.2f}), total {int(r.sum())}')
    print(f'\n## LVBench {nm} ({d}, n={len(lid)}, none key {nonek} right {int(n.sum())})'); [print('  '+x) for x in line]
    shift_stats(L,lid,opl,nonek,'own',nm); shift_stats(L,lid,opl,nonek,'other',nm)

