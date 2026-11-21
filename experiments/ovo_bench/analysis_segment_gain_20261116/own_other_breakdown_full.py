
import json, glob, collections, random
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
def load(d):
    Q={}
    for f in glob.glob(f'{B}/{d}/*.jsonl'):
        for l in open(f):
            x=json.loads(l)
            if x.get('kind')=='q': Q[x['id']]=x
    return Q
R={'127':load('results/r127/lvb'),'128':load('results/r128/eval/lvb'),'130':load('results/r130/lvb')}
KEY={'127':('g0.2:N:own','g0.2:N:other'),'128':('c0.2:own','c0.2:other'),'130':('g0.2:O:P:own','g0.2:O:P:other')}
meta={}
for l in open(f'{B}/data/lvb_full_stream.jsonl'):
    x=json.loads(l); meta[x['id']]=x
ids=sorted(R['130'])
def am(v): return max(range(len(v)),key=lambda i:v[i])
def ok(x,k,o):
    v=x['lg'].get(f'{k}@o{o}'); 
    if v is None: return None
    n=len(v); return am(v)==(x['gt']-o)%n
def pred(x,k,o=0): return am(x['lg'][f'{k}@o0'])
out=[]
P=lambda *a: out.append(' '.join(str(t) for t in a))
# sanity
for r in R:
    s0=sum(ok(R[r][i],'r0',0) for i in ids if 'r0@o0' in R[r][i]['lg']); s4=sum(ok(R[r][i],'r0',o) or 0 for i in ids for o in range(4) if 'r0@o0' in R[r][i]['lg'])
    own,oth=KEY[r]; a=sum(ok(R[r][i],own,0) for i in ids); b=sum(ok(R[r][i],oth,0) for i in ids)
    a4=sum(ok(R[r][i],own,o) for i in ids for o in range(4)); b4=sum(ok(R[r][i],oth,o) for i in ids for o in range(4))
    P('run',r,'store o0',s0,'store 4sum',s4,'own/other o0',a,b,'own/other 4sum',a4,b4)
# store-only reference: use r130's r0 (and per run own r0 if present)
def base(r,i,o): 
    x=R[r][i]; return ok(x,'r0',o) if f'r0@o{o}' in x['lg'] else ok(R['130'][i],'r0',o)
# task types
def tasks(i):
    t=R['130'][i]['task']; return [s.strip() for s in (t if isinstance(t,list) else str(t).split(','))]
tt=collections.Counter(t for i in ids for t in tasks(i)); P('tasks',dict(tt))
# evidence breadth
def ng(i): return len(R['130'][i].get('ev_groups') or [])
def bucket(i):
    g=ng(i); return '1 组' if g<=1 else ('2-3 组' if g<=3 else ('4-20 组' if g<=20 else '>20 组（几乎整段）'))
# per group: mean over 3 runs of own-store, other-store, own-other, o0 and 4-order average
def stats(sel, o_list):
    res=[]
    for r in R:
        own,oth=KEY[r]
        A=sum(ok(R[r][i],own,o) for i in sel for o in o_list); Bv=sum(ok(R[r][i],oth,o) for i in sel for o in o_list); S=sum(base(r,i,o) for i in sel for o in o_list)
        res.append((A-S,Bv-S,A-Bv))
    m=lambda j: round(sum(x[j] for x in res)/len(res)/len(o_list),1)
    return m(0),m(1),m(2),[x[2]/len(o_list) for x in res]
P('\n## by task (own-store / other-store / own-other; mean of 3 runs; o0 | 4-order avg)')
for t,_ in tt.most_common():
    sel=[i for i in ids if t in tasks(i)]
    a=stats(sel,[0]); b=stats(sel,[0,1,2,3]); P(t,len(sel),'| o0',a[:3],'runs own-other',a[3],'| 4avg',b[:3])
P('\n## by evidence breadth')
for bk in ['1 组','2-3 组','4-20 组','>20 组（几乎整段）']:
    sel=[i for i in ids if bucket(i)==bk]
    if not sel: continue
    a=stats(sel,[0]); b=stats(sel,[0,1,2,3]); P(bk,len(sel),'| o0',a[:3],'runs',a[3],'| 4avg',b[:3])
a=stats(ids,[0]); b=stats(ids,[0,1,2,3]); P('ALL',len(ids),'| o0',a[:3],a[3],'| 4avg',b[:3])
# consistency: own right & other wrong (o0) per run; overlap between runs vs chance
S={}
for r in R:
    own,oth=KEY[r]; S[r]=set(i for i in ids if ok(R[r][i],own,0) and not ok(R[r][i],oth,0)); 
T={}
for r in R:
    own,oth=KEY[r]; T[r]=set(i for i in ids if ok(R[r][i],oth,0) and not ok(R[r][i],own,0))
P('\n## own-right/other-wrong sets (o0):',{r:len(S[r]) for r in R},' reverse:',{r:len(T[r]) for r in R})
for a_,b_ in [('127','128'),('127','130'),('128','130')]:
    exp=len(S[a_])*len(S[b_])/len(ids)
    P(a_,b_,'overlap own>other',len(S[a_]&S[b_]),'expected by chance',round(exp,1),'| reverse overlap',len(T[a_]&T[b_]),'| own>other in one, other>own in other',len(S[a_]&T[b_])+len(T[a_]&S[b_]))
core=S['127']&S['128']&S['130']; P('in all 3 runs:',len(core), sorted(core))
for i in sorted(core):
    m=meta.get(i,{}); P(' -',i,R['130'][i]['task'],'ev groups',ng(i),'|',m.get('question','')[:110],'| opts',m.get('options'),'gt',m.get('gt'))
# letter bias: predicted letter distribution o0
P('\n## predicted letter distribution, original order (A/B/C/D)')
gtc=collections.Counter(R['130'][i]['gt'] for i in ids); P('gt',[gtc[k] for k in range(4)])
for r in R:
    own,oth=KEY[r]
    for k in (['r0'] if 'r0@o0' in R[r][ids[0]]['lg'] else [])+[own,oth]:
        c=collections.Counter(pred(R[r][i],k) for i in ids); P(r,k,[c[j] for j in range(4)])
print('\n'.join(out))

P2=[]
for r in R:
    own,oth=KEY[r]
    for k in ['r0',own,oth]:
        if f'{k}@o0' not in R[r][ids[0]]['lg'] and k=='r0': continue
        c=collections.Counter(am(R[r][i]['lg'][f'{k}@o{o}']) for i in ids for o in range(4))
        P2.append(f'{r} {k} positions over 4 orders {[c[j] for j in range(4)]}')
# gt position over 4 orders
c=collections.Counter((R['130'][i]['gt']-o)%len(R['130'][i]['lg']['r0@o0']) for i in ids for o in range(4)); P2.append(f'gt positions {[c[j] for j in range(4)]}')
# contextual-calibration style baseline: subtract per-position mean logit, estimated on the OTHER runs? use leave-one-video-out on store-only, per order
import math
def lsm(v): m=max(v); s=math.log(sum(math.exp(x-m) for x in v))+m; return [x-s for x in v]
for r in ['130']:
    x0=R[r]
    vids=sorted({x0[i]['video'] for i in ids})
    tot=0
    for o in range(4):
        for i in ids:
            others=[j for j in ids if x0[j]['video']!=x0[i]['video'] and len(x0[j]['lg']['r0@o0'])==len(x0[i]['lg']['r0@o0'])]
            n=len(x0[i]['lg']['r0@o0']); mu=[sum(lsm(x0[j]['lg'][f'r0@o{o}'])[p] for j in others)/len(others) for p in range(n)]
            v=[a-b for a,b in zip(lsm(x0[i]['lg'][f'r0@o{o}']),mu)]
            tot+= am(v)==(x0[i]['gt']-o)%n
        if o==0: o0=tot
    P2.append(f'store-only with leave-one-video-out per-position offset (run 130): o0 {o0}, 4-order total {tot} (avg {tot/4:.1f})')
print('\n'.join(P2))
