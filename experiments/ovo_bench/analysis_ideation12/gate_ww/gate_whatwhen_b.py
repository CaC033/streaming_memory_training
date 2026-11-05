# gate_whatwhen_b.py — follow-up: (a) DeltaS vs store A clock-specific contrast; (b) margin readout + power on the <=2 GPU-h subset
import json, glob, os, re, collections, sys
import numpy as np
OB='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; G=OB+'/analysis_ideation12/gate_ww'
rng=np.random.default_rng(13)
def load(pats, cond, reading='main', pref=None):
    D={}
    for p in pats:
        for f in sorted(glob.glob(OB+'/'+p)):
            if not os.path.isfile(f) or (pref and not os.path.basename(f).startswith(pref)): continue
            for l in open(f, errors='ignore'):
                try: x=json.loads(l)
                except: continue
                if x.get('kind') not in (None,'q') or 'logits' not in x: continue
                if x.get('cond')==cond and x.get('reading')==reading and x.get('M')==8192 and x.get('score_kind')=='use': D[x['id']]=x
    return D
MT=['results/lvb_main/*.jsonl','results/lvb_topup/*.jsonl']
S=dict(sN=load(['results/lvb_abl/*.jsonl'],'store'), sG=load(MT,'store',pref='store_use_b0'), r22=load(['results/r22/lvb_p*.jsonl'],'store'),
       full=load(MT,'full',pref='full_use_b0'), deltas=load(MT,'deltas',pref='deltas_use_b4'), nN=load(['results/lvb_abl/*.jsonl'],'store','no_store'))
R=json.load(open(G+'/ww_rows.json'))
def corr(i,k): x=S[k].get(i); return None if x is None else int(int(np.argmax(x['logits']))==x['gt'])
def marg(i,k):
    x=S[k].get(i)
    if x is None: return None
    lg=np.array(x['logits'],float); return float(lg[x['gt']]-np.delete(lg,x['gt']).max())
def vboot(U,stat,B=2000):
    vids=sorted(set(u[0] for u in U)); by=collections.defaultdict(list)
    for v,x in U: by[v].append(x)
    e=stat([x for v,x in U]); bs=[]
    for _ in range(B):
        pk=rng.choice(len(vids),len(vids)); bs.append(stat([x for j in pk for x in by[vids[j]]]))
    lo,hi=np.nanpercentile(bs,[2.5,97.5]); return e,lo,hi
f=lambda t:'%+.2f [%+.2f, %+.2f]'%t
def dd(v):
    a=[x for g,x in v if g]; b=[x for g,x in v if not g]; return np.mean(a)-np.mean(b)
print('## a  clock-specific contrast between two conditions: (A - B) on clock minus (A - B) on non-clock')
for flag in ('qclk','clock'):
    for a,b in (('deltas','sN'),('deltas','sG'),('sG','sN'),('r22','sG'),('full','sN'),('full','deltas')):
        U=[(r['video'],(r[flag],100*(corr(r['id'],a)-corr(r['id'],b)))) for r in R if corr(r['id'],a) is not None and corr(r['id'],b) is not None]
        M=[(r['video'],(r[flag],marg(r['id'],a)-marg(r['id'],b))) for r in R if marg(r['id'],a) is not None and marg(r['id'],b) is not None]
        print('[%s] %s-%s acc pp %s | gt-margin %s'%(flag,a,b,f(vboot(U,dd)),f(vboot(M,dd))))
print('\n## b  <=2 GPU-h subset (21 videos chosen by lost-bucket clock questions per hour)')
sub=set(json.load(open(G+'/subset_lostrate.json')))
P=[r for r in R if r['video'] in sub]; C=[r for r in P if r['clock']]
print('subset questions %d, clock %d, lost-bucket clock %d, videos %d, hours %.1f'%(len(P),len(C),sum(r['bk'].startswith('lost') for r in C),len(sub),sum(max(r['dur'] for r in R if r['video']==v) for v in sub)/3600))
for a,b in (('full','sG'),('full','sN'),('sG','sN'),('r22','sG')):
    U=[(r['video'],corr(r['id'],a)-corr(r['id'],b)) for r in C]; Mg=[(r['video'],marg(r['id'],a)-marg(r['id'],b)) for r in C]
    ea=vboot(U,lambda v:float(np.sum(v))); em=vboot(Mg,lambda v:float(np.mean(v)))
    print('clock %s-%s: acc diff %+d q [%+.0f,%+.0f] half-width %.1f q -> MDE80 %.1f q | margin %s half-width %.3f -> MDE80 %.3f'%(a,b,ea[0],ea[1],ea[2],(ea[2]-ea[1])/2,(ea[2]-ea[1])/2*2.8/1.96,f(em),(em[2]-em[1])/2,(em[2]-em[1])/2*2.8/1.96))
    M2=[(r['video'],(r['clock'],marg(r['id'],a)-marg(r['id'],b))) for r in P]
    print('   clock-minus-nonclock margin contrast %s-%s on subset: %s'%(a,b,f(vboot(M2,dd))))
print('subset clock acc: full %.1f sG %.1f sN %.1f deltas %.1f'%tuple(100*np.mean([corr(r['id'],k) for r in C]) for k in ('full','sG','sN','deltas')))
print('budget: 48 bins x 10.67 non-visual tokens = %d tokens = %.1f%% of 8192; 32 bins = %d tokens'%(48*10.67,100*48*10.67/8192,32*10.67))
durs=sorted(set((r['video'],r['dur']) for r in R)); d=np.array([x[1] for x in durs])
print('video duration h: median %.2f max %.2f -> bin width at 48 bins: median %.0f s max %.0f s'%(np.median(d)/3600,d.max()/3600,np.median(d)/48,d.max()/48))

