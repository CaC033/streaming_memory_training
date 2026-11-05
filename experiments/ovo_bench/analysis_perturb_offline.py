
import json,glob,collections,random,math,re,statistics as st
R='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/'
L=collections.defaultdict(dict); task={}; vid={}; GT={}
for f in sorted(glob.glob(R+'results/lvb_rec12/*.jsonl')):
    for l in open(f):
        r=json.loads(l)
        if r.get('kind')!='q': continue
        L[r['reading']].setdefault(r['id'],r['logits']); task[r['id']]=r['task']; vid[r['id']]=r['video']; GT[r['id']]=r['gt']
QT={json.loads(l)['id']:json.loads(l)['question'] for l in open(R+'data/lvb_full_stream.jsonl')}
need=['main','rec_multi_m','rec_multi_other_m','rec_multi','rec_multi_other']
ids=sorted(set.intersection(*[set(L[k]) for k in need])); n=len(ids)
AGG={'event understanding','temporal grounding','summarization'}
def lsm(x):
    m=max(x); s=math.log(sum(math.exp(v-m) for v in x)); return [v-m-s for v in x]
LP={k:{i:lsm(L[k][i]) for i in ids} for k in need}
def am(v): return max(range(len(v)),key=lambda j:v[j])
def pmax(i,k): return math.exp(max(LP[k][i]))
# text rule for "read the record": questions about what happens / order / time spans / overall content
AGG_RE=re.compile(r"(what happen|what (is|was) the video about|summar|main (idea|content|topic)|overall|before|after|first|then|finally|during|from \d{1,2}:\d{2}|\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}|what (do|does|did|are|is|was|were) .{0,40}(do|doing)\b|sequence|order|process|steps?\b|event)",re.I)
DET_RE=re.compile(r"^(who|how many|what colou?r|what is the name|what's the name|which (brand|color|colour|number|team|player|country|year)|what (number|time|year|brand|score))",re.I)
def rule(i):
    q=QT[i].strip(); return bool(AGG_RE.search(q)) and not DET_RE.search(q)
rr=[rule(i) for i in ids]; lab=[task[i] in AGG for i in ids]
tp=sum(a and b for a,b in zip(rr,lab)); print('text rule: reads on %d/%d questions; precision for aggregation types %.2f, recall %.2f'%(sum(rr),n,tp/max(1,sum(rr)),tp/sum(lab)))
byv=collections.defaultdict(list)
for i in ids: byv[vid[i]].append(i)
VS=sorted(byv)
def boot(d,sub,B=2000,seed=0):
    ss=set(sub); per={}
    for v in VS:
        q=[i for i in byv[v] if i in ss]
        if q: per[v]=(sum(d[i] for i in q),len(q))
    vs=sorted(per); rng=random.Random(seed); out=[]
    for _ in range(B):
        sm=[per[rng.choice(vs)] for _ in vs]; out.append(100*sum(x for x,_ in sm)/sum(y for _,y in sm))
    out.sort(); return 100*sum(x for x,_ in per.values())/sum(y for _,y in per.values()),out[int(.025*B)],out[int(.975*B)]
def corr(i,pred): return int(pred==GT[i])
# methods: functions (i, param, own, oth) -> predicted index; params chosen on the other half of videos (2-fold), 5 random splits
def m_always(i,p,o,x): return am(LP[o][i])
def m_type(i,p,o,x): return am(LP[o][i]) if task[i] in AGG else am(LP['main'][i])
def m_rule(i,p,o,x): return am(LP[o][i]) if rule(i) else am(LP['main'][i])
def m_conf(i,p,o,x): return am(LP[o][i]) if pmax(i,'main')<p else am(LP['main'][i])
def m_pick(i,p,o,x): return am(LP[o][i]) if pmax(i,o)>pmax(i,'main')+p else am(LP['main'][i])
def m_contrast(i,p,o,x): return am([LP['main'][i][j]+p*(LP[o][i][j]-LP[x][i][j]) for j in range(len(LP['main'][i]))])
def m_contrast2(i,p,o,x): return am([LP[o][i][j]+p*(LP['main'][i][j]-LP[x][i][j]) for j in range(len(LP['main'][i]))])
def m_rule_contrast(i,p,o,x): return m_contrast(i,p,o,x) if rule(i) else am(LP['main'][i])
def m_rule_conf(i,p,o,x): return am(LP[o][i]) if (rule(i) or pmax(i,'main')<p) else am(LP['main'][i])
G={'always':[None],'type labels (oracle)':[None],'text rule':[None],'low visual confidence':[.3,.35,.4,.45,.5,.55,.6,.7,.8,1.01],
   'pick more confident':[-.2,-.1,-.05,0,.05,.1,.2],'cancel common shift: main + l(own-other)':[0,.25,.5,.75,1,1.5,2,3],
   'cancel common shift: own + l(main-other)':[0,.25,.5,.75,1,1.5,2],'text rule + cancel shift':[0,.25,.5,.75,1,1.5,2,3],'text rule or low confidence':[0,.3,.4,.5,.6,.7]}
F={'always':m_always,'type labels (oracle)':m_type,'text rule':m_rule,'low visual confidence':m_conf,'pick more confident':m_pick,
   'cancel common shift: main + l(own-other)':m_contrast,'cancel common shift: own + l(main-other)':m_contrast2,'text rule + cancel shift':m_rule_contrast,'text rule or low confidence':m_rule_conf}
base={i:corr(i,am(LP['main'][i])) for i in ids}
agg=[i for i in ids if task[i] in AGG]; det=[i for i in ids if task[i] not in AGG]
for own,oth,lab_ in (('rec_multi_m','rec_multi_other_m','same budget'),('rec_multi','rec_multi_other','+2K')):
    print('\n######## record read %s (own = %s, null = %s)'%(lab_,own,oth))
    print('%-42s %s'%('method','minus visual-only: all [CI] | aggregation | detail ; mean over 5 splits ; changed answers own / with other-video record as input'))
    for nm,grid in G.items():
        accs=[]; preds0=None
        for sd in range(5):
            rng=random.Random(sd); vv=VS[:]; rng.shuffle(vv); half=set(vv[:len(vv)//2]); pred={}
            for fold in (0,1):
                tr=[i for i in ids if (vid[i] in half)==(fold==0)]; te=[i for i in ids if (vid[i] in half)!=(fold==0)]
                p=max(grid,key=lambda p:sum(corr(i,F[nm](i,p,own,oth)) for i in tr)) if grid[0] is not None else None
                for i in te: pred[i]=F[nm](i,p,own,oth)
            accs.append(100*sum(corr(i,pred[i]) for i in ids)/n-100*sum(base.values())/n)
            if sd==0: preds0=pred
        d={i:corr(i,preds0[i])-base[i] for i in ids}
        a=boot(d,ids); g=boot(d,agg); dd=boot(d,det)
        ch=100*sum(preds0[i]!=am(LP['main'][i]) for i in ids)/n
        print('%-42s %+5.1f [%+4.1f,%+4.1f] | %+5.1f | %+5.1f ; %+5.1f ; changed %.1f%%'%(nm,a[0],a[1],a[2],g[0],dd[0],st.mean(accs),ch))
# placebo check for the best gating rules: same rule but reading the other video's record
print('\nplacebo: same gating, reading the OTHER video record (same budget)')
for nm in ['text rule','low visual confidence','pick more confident']:
    pred={}
    rng=random.Random(0); vv=VS[:]; rng.shuffle(vv); half=set(vv[:len(vv)//2]); grid=G[nm]
    for fold in (0,1):
        tr=[i for i in ids if (vid[i] in half)==(fold==0)]; te=[i for i in ids if (vid[i] in half)!=(fold==0)]
        p=max(grid,key=lambda p:sum(corr(i,F[nm](i,p,'rec_multi_other_m','rec_multi_other_m')) for i in tr)) if grid[0] is not None else None
        for i in te: pred[i]=F[nm](i,p,'rec_multi_other_m','rec_multi_other_m')
    d={i:corr(i,pred[i])-base[i] for i in ids}; a=boot(d,ids); g=boot(d,agg)
    print('  %-28s %+5.1f [%+4.1f,%+4.1f] | agg %+5.1f'%(nm,a[0],a[1],a[2],g[0]))

