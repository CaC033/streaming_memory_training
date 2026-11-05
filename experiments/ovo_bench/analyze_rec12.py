
import json,glob,collections,random,math
R='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/'
C=collections.defaultdict(dict); task={}; vid={}; ntx=collections.defaultdict(list); ptok={}
for f in sorted(glob.glob(R+'lvb_rec12/*.jsonl')):
    for l in open(f):
        try: r=json.loads(l)
        except: continue
        if r.get('kind')!='q': continue
        C[r['reading']].setdefault(r['id'],r['correct']); task[r['id']]=r['task']; vid[r['id']]=r['video']
        if 'n_text' in r: ntx[r['reading']].append(r['n_text'])
        if r['reading']=='pyr_full': ptok[r['id']]=r['n_text']
NAMES=['main','drop_only','rec_unifill','rec_unifill_m','rec_multi','rec_multi_m','rec_notes','rec_notes_m','rec_multi_other','rec_multi_other_m','pyr_allcaps','pyr_full','pyr_full_other']
ids=set(C['main'])
for k in NAMES: ids&=set(C[k])
ids=sorted(ids); n=len(ids); print('common n',n,'videos',len(set(vid[i] for i in ids)))
AGG={'event understanding','temporal grounding','summarization'}; agg=[i for i in ids if task[i] in AGG]
byv=collections.defaultdict(list)
for i in ids: byv[vid[i]].append(i)
VS=sorted(byv)
def boot(fn,sub,B=2000,seed=0):
    ss=set(sub); per={}
    for v in VS:
        q=[i for i in byv[v] if i in ss]
        if q: per[v]=(sum(fn(i) for i in q),len(q))
    vs=sorted(per); rng=random.Random(seed); out=[]
    for _ in range(B):
        sm=[per[rng.choice(vs)] for _ in vs]; out.append(100*sum(x for x,_ in sm)/sum(y for _,y in sm))
    out.sort(); return 100*sum(x for x,_ in per.values())/sum(y for _,y in per.values()), out[int(.025*B)], out[int(.975*B)]
tl=['event understanding','temporal grounding','summarization','entity recognition','key information retrieval','reasoning']
def acc(k,s): return 100*sum(C[k][i] for i in s)/len(s) if s else float('nan')
print('\naccuracy: all / agg / EU / TG / Sum / ER / KIR / Rea ; text tokens median')
for k in NAMES:
    nt=sorted(ntx.get(k,[])); m=nt[len(nt)//2] if nt else 0
    print('%-18s %5.1f %5.1f '%(k,acc(k,ids),acc(k,agg))+' '.join('%5.1f'%acc(k,[i for i in ids if task[i]==t]) for t in tl)+'  %d'%m)
print('\npaired differences (video bootstrap 95%% CI): all | aggregation types (n=%d)'%len(agg))
P=[(k,'main') for k in NAMES[1:]]+[('rec_multi_m','rec_multi_other_m'),('rec_multi','rec_multi_other'),('rec_multi_m','rec_unifill_m'),('rec_notes_m','rec_unifill_m'),
   ('rec_multi_m','drop_only'),('pyr_full','pyr_allcaps'),('pyr_full','pyr_full_other'),('pyr_allcaps','pyr_full_other')]
for a,b in P:
    f=lambda i,a=a,b=b: C[a][i]-C[b][i]
    print('%-18s - %-18s %+5.1f [%+5.1f,%+5.1f] | %+5.1f [%+5.1f,%+5.1f]'%((a,b)+boot(f,ids)+boot(f,agg)))
print('\nper type, minus main (points)')
for k in ['rec_multi','rec_multi_m','rec_multi_other_m','pyr_allcaps','pyr_full','pyr_full_other']:
    print('%-18s '%k+' '.join('%s %+5.1f'%(t[:5],acc(k,[i for i in ids if task[i]==t])-acc('main',[i for i in ids if task[i]==t])) for t in tl))
print('\n2x2 vs main (both, only reading, only main, neither) and share of main-correct kept')
for k in ['rec_multi_m','rec_multi_other_m','pyr_full','pyr_full_other','pyr_allcaps']:
    t=collections.Counter((C[k][i],C['main'][i]) for i in ids)
    print('%-18s %4d %4d %4d %4d  kept %.1f%%'%(k,t[(1,1)],t[(1,0)],t[(0,1)],t[(0,0)],100*t[(1,1)]/max(1,(t[(1,1)]+t[(0,1)]))))
qs=sorted(ids,key=lambda i:ptok.get(i,0)); T=len(qs)//3
print('\npyr_full - main by hierarchy length tercile (short/mid/long):',' '.join('%+5.1f'%(acc('pyr_full',s)-acc('main',s)) for s in (qs[:T],qs[T:2*T],qs[2*T:])))


print('\ntype-routed (record read only on event understanding / temporal grounding / summarization; LVBench type labels, optimistic):')
for k in ['rec_multi_m','rec_multi','rec_unifill_m','pyr_full']:
    f=lambda i,k=k: (C[k][i] if task[i] in AGG else C['main'][i]) - C['main'][i]
    print('  %-16s %+5.1f [%+5.1f,%+5.1f]'%((k,)+boot(f,ids)))

