
import json,glob,os,collections,math,random
R='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/'
C={}  # cond -> id -> (correct, logits)
task={}; vid={}; GT={}
def put(cond,i,corr,lg):
    C.setdefault(cond,{}).setdefault(i,(corr,lg))
for d in ['lvb_main','lvb_topup']:
    for f in sorted(glob.glob(R+d+'/*.jsonl')):
        if os.path.isdir(f): continue
        b=os.path.basename(f).split('_p')[0].replace('.jsonl','')
        if 'qwx' in b: b='full_use_b0_M8192'
        for l in open(f):
            try:r=json.loads(l)
            except:continue
            if r.get('kind')!='q':continue
            name={'store_use_b0_M8192':'A','full_use_b0_M8192':'full','window_use_b0_M8192':'recent','deltas_use_b4_M8192':'deltas'}.get(b)
            if name is None: continue
            if r['reading']=='main': put(name,r['id'],r['correct'],r['logits'])
            elif name=='A' and r['reading']=='other_store': put('A_otherstore',r['id'],r['correct'],r['logits'])
            task[r['id']]=r['task']; vid[r['id']]=r['video']; GT[r['id']]=r['gt']
for f in sorted(glob.glob(R+'lvb_sem/*.jsonl')):
    for l in open(f):
        try:r=json.loads(l)
        except:continue
        if r.get('kind')!='q':continue
        if r['reading'] in ('cap_kv','cap_kv_other','cap_text','text_alone','text_alone_other','sdpa_ref','main'):
            put('sem:'+r['reading'],r['id'],r['correct'],r['logits'])
for d in ['lvb_captext_hr','lvb_captext_old']:
    for f in sorted(glob.glob(R+d+'/*.jsonl')):
        for l in open(f):
            try:r=json.loads(l)
            except:continue
            for k,lg in r['res'].items():
                p=max(range(4),key=lambda j:lg[j]); put(k,r['id'],int(p==r['gt']),lg)
            task.setdefault(r['id'],r['task']); vid.setdefault(r['id'],r['video']); GT.setdefault(r['id'],r['gt'])

for f in sorted(glob.glob(R+'lvb_notes/p*.jsonl')):
    for l in open(f):
        try:r=json.loads(l)
        except:continue
        for k,lg in r['res'].items():
            p=max(range(len(lg)),key=lambda j:lg[j]); put('n:'+k,r['id'],int(p==r['gt']),lg)
        task.setdefault(r['id'],r['task']); vid.setdefault(r['id'],r['video']); GT.setdefault(r['id'],r['gt'])
NC=['n:q_only','n:uni','n:unifill','n:recent','n:multi','n:notes','n:multi_other','n:notes_other']
ids=set(C['A'])
for k in ['hr:all','hr:ret12','q_only']+NC: ids&=set(C[k])
ids=sorted(ids); n=len(ids); print('common n',n)
AGG=set(['event understanding','temporal grounding','summarization'])
agg=[i for i in ids if task[i] in AGG]; print('aggregation-type n',len(agg))
byv=collections.defaultdict(list)
for i in ids: byv[vid[i]].append(i)
VS=sorted(byv)
def lsm(x):
    m=max(x); s=math.log(sum(math.exp(v-m) for v in x)); return [v-m-s for v in x]
def boot_diff(fn, sub, B=2000, seed=0):
    """fn(i) -> per-question difference (in 0/1 units); video bootstrap over videos having questions in sub."""
    sset=set(sub); per={}
    for v in VS:
        q=[i for i in byv[v] if i in sset]
        if q: per[v]=(sum(fn(i) for i in q),len(q))
    vs=sorted(per); rng=random.Random(seed); out=[]
    for _ in range(B):
        sm=[per[rng.choice(vs)] for _ in vs]; out.append(100*sum(x for x,_ in sm)/sum(y for _,y in sm))
    out.sort(); est=100*sum(x for x,_ in per.values())/sum(y for _,y in per.values())
    return est,out[int(.025*B)],out[int(.975*B)]
def acc(k,s): return 100*sum(C[k][i][0] for i in s)/len(s) if s else float('nan')
print('\naccuracy: all / aggregation types / EU / TG / Sum / ER / KIR / Rea')
tl=['event understanding','temporal grounding','summarization','entity recognition','key information retrieval','reasoning']
for k in ['A','full','recent','hr:all','hr:ret12','q_only']+NC:
    print('%-16s %5.1f %5.1f '%(k,acc(k,ids),acc(k,agg))+' '.join('%5.1f'%acc(k,[i for i in ids if task[i]==t]) for t in tl))
print('\npaired differences (points, video bootstrap 95% CI): all | aggregation types')
pairs=[('n:notes','n:unifill'),('n:multi','n:unifill'),('n:notes','n:uni'),('n:multi','n:uni'),('n:unifill','n:uni'),('n:recent','n:unifill'),
       ('n:notes','n:multi'),('n:notes','hr:all'),('n:multi','hr:all'),('n:unifill','hr:all'),('n:notes','n:notes_other'),('n:multi','n:multi_other'),('n:q_only','q_only')]
for a,b in pairs:
    f=lambda i,a=a,b=b: C[a][i][0]-C[b][i][0]
    e1=boot_diff(f,ids); e2=boot_diff(f,agg)
    print('%-12s - %-12s  %+5.1f [%+5.1f,%+5.1f] | %+5.1f [%+5.1f,%+5.1f]'%((a,b)+e1+e2))
print('\nper type differences vs unifill (point estimates)')
for a in ['n:notes','n:multi','n:recent','n:uni']:
    print('%-10s '%a+' '.join('%s %+5.1f'%(t[:5],acc(a,[i for i in ids if task[i]==t])-acc('n:unifill',[i for i in ids if task[i]==t])) for t in tl))
# 2x2 on aggregation types
for a in ['n:notes','n:multi']:
    t=collections.Counter((C[a][i][0],C['n:unifill'][i][0]) for i in agg)
    print('2x2 agg %s vs unifill: both %d only-%s %d only-unifill %d neither %d'%(a,t[(1,1)],a,t[(1,0)],t[(0,1)],t[(0,0)]))
# fusion with store A, 2-fold cross-fitted by video
random.seed(0); vv=VS[:]; random.shuffle(vv); half=set(vv[:len(vv)//2])
W=[0,0.1,0.2,0.3,0.5,0.7,1.0,1.5,2.0]
def fpred(i,b,w):
    la=lsm(C['A'][i][1]); lb=lsm(C[b][i][1]); f=[la[j]+w*lb[j] for j in range(len(la))]; return int(max(range(len(f)),key=lambda j:f[j])==GT[i])
WSEL={}
for b in ['n:uni','n:unifill','n:recent','n:multi','n:notes','n:multi_other','n:notes_other','hr:all','hr:ret12']:
    for fold in (0,1):
        tr=[i for i in ids if (vid[i] in half)==(fold==0)]
        WSEL[(b,fold)]=max(W,key=lambda w:sum(fpred(i,b,w) for i in tr))
def fused(i,b): fold=0 if vid[i] not in half else 1; return fpred(i,b,WSEL[(b,fold)])
print('\nfusion with store A (weights picked on the other half of videos): fused - A, all | aggregation types; weights')
for b in ['n:uni','n:unifill','n:recent','n:multi','n:notes','n:multi_other','n:notes_other','hr:all','hr:ret12']:
    f=lambda i,b=b: fused(i,b)-C['A'][i][0]
    print('%-14s %+5.1f [%+5.1f,%+5.1f] | %+5.1f [%+5.1f,%+5.1f]  w=%s'%((b,)+boot_diff(f,ids)+boot_diff(f,agg)+((WSEL[(b,0)],WSEL[(b,1)]),)))
for a,b in [('n:notes','n:notes_other'),('n:multi','n:multi_other'),('n:notes','n:unifill'),('n:multi','n:unifill')]:
    f=lambda i,a=a,b=b: fused(i,a)-fused(i,b)
    print('fusion %-10s - %-14s %+5.1f [%+5.1f,%+5.1f] | %+5.1f [%+5.1f,%+5.1f]'%((a,b)+boot_diff(f,ids)+boot_diff(f,agg)))
# record statistics
import statistics as stt
RD=R+'lvb_notes/rec/'; recs=[json.load(open(f)) for f in sorted(glob.glob(RD+'*.json'))]
print('\nrecords',len(recs))
for k in ['uni','unifill','recent','multi','notes']: print(' ntok %-8s median %d min %d'%(k,stt.median(r['ntok'][k] for r in recs),min(r['ntok'][k] for r in recs)))
tot_s=sum(r['dur'] for r in recs); g=sum(r['gen_s_share'] for r in recs)
print(' generation GPU-s per video second (both generated records together, lockstep share): %.3f'%(g/tot_s))
hs=collections.Counter()
for r in recs: hs.update(r['hit_limit'])
print(' hit output limit:',dict(hs),' empty outputs',sum(r['n_empty_out'] for r in recs))
pk=[r['notes_parse_ok_bad'] for r in recs]; print(' notes op lines ok %d bad %d'%(sum(a for a,_ in pk),sum(b for _,b in pk)))
print(' final entities median %d; ids used median %d; multi top level median %d'%(stt.median(r['n_entities_final'] for r in recs),stt.median(r['next_entity_id'] for r in recs),stt.median(max(r['multi_levels']) for r in recs)))

