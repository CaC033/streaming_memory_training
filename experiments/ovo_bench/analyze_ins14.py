
import json,glob,collections,random,statistics as st
R='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/'
C=collections.defaultdict(dict); task={}; vid={}; ntx=collections.defaultdict(list)
for f in sorted(glob.glob(R+'lvb_ins14/ins_p*.jsonl')):
    for l in open(f):
        try: r=json.loads(l)
        except: continue
        if r.get('kind')!='q': continue
        C[r['reading']].setdefault(r['id'],r['correct']); task[r['id']]=r['task']; vid[r['id']]=r['video']
        if 'n_text' in r: ntx[r['reading']].append(r['n_text'])
NAMES=['main','ins','ins_m','ins_other_m','hr_m','old_m']
ids=set(C['main'])
for k in ['ins','ins_m','hr_m','old_m']: ids&=set(C[k])
ids=sorted(ids); oth=[i for i in ids if i in C['ins_other_m']]
print('questions',len(ids),'videos',len(set(vid[i] for i in ids)),'with other-video record',len(oth))
AGG={'event understanding','temporal grounding','summarization'}
byv=collections.defaultdict(list)
for i in ids: byv[vid[i]].append(i)
def boot(fn,sub,B=2000,seed=0):
    ss=set(sub); per={}
    for v in byv:
        q=[i for i in byv[v] if i in ss]
        if q: per[v]=(sum(fn(i) for i in q),len(q))
    vs=sorted(per); rng=random.Random(seed); out=[]
    for _ in range(B):
        sm=[per[rng.choice(vs)] for _ in vs]; out.append(100*sum(x for x,_ in sm)/sum(y for _,y in sm))
    out.sort(); return 100*sum(x for x,_ in per.values())/sum(y for _,y in per.values()), out[int(.025*B)], out[int(.975*B)]
def acc(k,s): s=[i for i in s if i in C[k]]; return (100*sum(C[k][i] for i in s)/len(s), len(s)) if s else (float('nan'),0)
agg=[i for i in ids if task[i] in AGG]; oagg=[i for i in oth if task[i] in AGG]
print('aggregation-type questions',len(agg))
print('\naccuracy all / agg (n) ; text tokens median')
for k in NAMES:
    nt=sorted(ntx.get(k,[])); m=nt[len(nt)//2] if nt else 0
    s_=oth if k=='ins_other_m' else ids; g_=oagg if k=='ins_other_m' else agg
    print('%-12s %5.1f (%d) / %5.1f (%d)  %d'%((k,)+acc(k,s_)+acc(k,g_)+(m,)))
print('\npaired differences (video bootstrap 95% CI): all | aggregation types')
for a,b,s_,g_ in [('ins_m','main',ids,agg),('ins','main',ids,agg),('hr_m','main',ids,agg),('old_m','main',ids,agg),('ins_m','hr_m',ids,agg),('ins_m','old_m',ids,agg),
                  ('ins_m','ins_other_m',oth,oagg),('main','main',oth,oagg)]:
    if a==b: continue
    f=lambda i,a=a,b=b: C[a][i]-C[b][i]
    print('%-8s - %-12s %+5.1f [%+5.1f,%+5.1f] | %+5.1f [%+5.1f,%+5.1f]'%((a,b)+boot(f,s_)+boot(f,g_)))
recs=[json.load(open(f)) for f in sorted(glob.glob(R+'lvb_ins/rec/*.json'))]
recs=[r for r in recs if r['video'] in byv]
vs=sum(r['video_s'] for r in recs); w=sum(r['write_s'] for r in recs); m=sum(r['merge_s'] for r in recs); t=sum(r['total_s'] for r in recs)
L=[b-a for r in recs for a,b,_ in r['events']]
print('\nrecords',len(recs),'events',len(L),'mean event %.1f s median %.0f'%(st.mean(L),st.median(L)),'triggers',dict(sum((collections.Counter(r['triggers']) for r in recs),collections.Counter())))
print('GPU s per video s: stream (total - write - merge) %.3f, write %.3f, merge %.3f, write+merge / stream %.2fx'%((t-w-m)/vs,w/vs,m/vs,(w+m)/(t-w-m)))
print('write outputs at limit %d / %d; record tokens median %d'%(sum(r['write_hit_limit'] for r in recs),len(L),st.median(r['record_tok'] for r in recs)))
print('note: total_s includes question readings at the end of each video')

