
import json,glob,collections,random,statistics as st
R='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/'
C=collections.defaultdict(dict); task={}; vid={}; ntx=collections.defaultdict(list); L15={}
for f in sorted(glob.glob(R+'lvb_kf15/kf_p*.jsonl')):
    for l in open(f):
        try: r=json.loads(l)
        except: continue
        if r.get('kind')!='q': continue
        C[r['reading']].setdefault(r['id'],r['correct']); task[r['id']]=r['task']; vid[r['id']]=r['video']
        if r['reading']=='main': L15[r['id']]=r['logits']
        if 'n_text' in r: ntx[r['reading']].append(r['n_text'])
L14={}
for f in sorted(glob.glob(R+'lvb_ins14/ins_p*.jsonl')):
    for l in open(f):
        if '"reading": "main"' in l: r=json.loads(l); L14[r['id']]=r['logits']
same=sum(L15[i]==L14.get(i) for i in L15); print('main logits identical to ovo-14:',same,'/',len(L15))
NAMES=['main','kf','kf_m','kf4_m','kf_other_m','ins_m','hr_m','old_m']
ids=set(C['main'])
for k in ['kf','kf_m','kf4_m','ins_m','hr_m','old_m']: ids&=set(C[k])
ids=sorted(ids); oth=[i for i in ids if i in C['kf_other_m']]
AGG={'event understanding','temporal grounding','summarization'}; agg=[i for i in ids if task[i] in AGG]; oagg=[i for i in oth if task[i] in AGG]
print('questions',len(ids),'agg',len(agg),'with other',len(oth))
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
def acc(k,s): s=[i for i in s if i in C[k]]; return 100*sum(C[k][i] for i in s)/len(s) if s else float('nan')
print('\naccuracy all / agg ; on other-video subset all / agg ; text tokens median')
for k in NAMES:
    nt=sorted(ntx.get(k,[])); m=nt[len(nt)//2] if nt else 0
    print('%-11s %5.1f / %5.1f ; %5.1f / %5.1f ; %d'%(k,acc(k,ids),acc(k,agg),acc(k,oth),acc(k,oagg),m))
print('\npaired differences (video bootstrap 95% CI): all | aggregation types')
for a,b,s_,g_ in [('kf_m','main',ids,agg),('kf','main',ids,agg),('kf4_m','main',ids,agg),('hr_m','main',ids,agg),('ins_m','main',ids,agg),('old_m','main',ids,agg),
                  ('kf_m','hr_m',ids,agg),('kf4_m','hr_m',ids,agg),('kf_m','ins_m',ids,agg),('kf_m','old_m',ids,agg),('kf_m','kf_other_m',oth,oagg)]:
    f=lambda i,a=a,b=b: C[a][i]-C[b][i]
    print('%-6s - %-11s %+5.1f [%+5.1f,%+5.1f] | %+5.1f [%+5.1f,%+5.1f]'%((a,b)+boot(f,s_)+boot(f,g_)))
for d,nm in (('lvb_kf/rec','2 moments'),('lvb_kf4/rec','4 moments')):
    recs=[json.load(open(f)) for f in sorted(glob.glob(R+d+'/*.json'))]
    vs=sum(r['video_s'] for r in recs); w=sum(r['write_s'] for r in recs); m=sum(r['merge_s'] for r in recs); dc=sum(r['decode_s'] for r in recs)
    ne=sum(r['n_events'] for r in recs)
    print('\n%s: records %d events %d; GPU s per video s write %.3f merge %.3f total %.3f (= %.2fx the ovo-14 stream 0.082); frame decode CPU %.3f; visual tok/event %.0f gen tok/event %.0f; hits %d; record tok median %d'%(
        nm,len(recs),ne,w/vs,m/vs,(w+m)/vs,(w+m)/vs/0.082,dc/vs,sum(r['video_tok'] for r in recs)/ne,sum(r['gen_tok'] for r in recs)/ne,sum(r['hit_limit'] for r in recs),st.median(r['record_tok'] for r in recs)))

