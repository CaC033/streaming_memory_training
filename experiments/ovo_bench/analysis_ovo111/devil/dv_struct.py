
import json, glob, numpy as np, collections
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R=f'{B}/results/r111/train'
VS={s['target']:s for s in json.load(open(f'{B}/data/vmt/streams_val2.json'))}; PK=json.load(open(f'{B}/results/r111/val_pick.json'))['targets']
QF={x['id']:x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
TR=json.load(open(f'{B}/data/vmt/streams_train_askall.json'))+json.load(open(f'{B}/data/vmt/streams_train_extra.json'))
def load(d):
    rows=[json.loads(l) for f in sorted(glob.glob(f'{R}/{d}/*.jsonl')) for l in open(f)]
    return {(r['target'],r['id']):r for r in rows if r['kind']=='q'}
V=load('val_step150'); G=load('diag_step150'); ids=sorted(V)
rt=lambda Q,i,k: int(np.argmax(Q[i]['lg'][k])==Q[i]['gt'])
print('## stream structure')
pin_val=set(); 
for t in PK:
    s=VS[t]; p=VS[s['partner']]; st=[pc['stem'] for pc in s['pieces']]; sp=[pc['stem'] for pc in p['pieces']]
    pin_val|=set(st)
    ov=set(st)&set(sp)
    print(t, s['source'],'nT',s['nT'],'| partner',s['partner'],p['source'],'nT',p['nT'],'partner in pick',s['partner'] in PK,'| pieces',len(st),'srcs',[pc['source'][:3] for pc in s['pieces']],'| shared stems with partner stream',len(ov))
print('partner sources vs target sources', collections.Counter((VS[t]['source'],VS[VS[t]['partner']]['source']) for t in PK))
print('\n## asked-video presence in partner stream')
pres=collections.Counter()
for i in ids:
    r=V[i]; p=VS[VS[r['target']]['partner']]; pres[(r['is_target'], r['stem'] in [pc['stem'] for pc in p['pieces']])]+=1
print('(is_target, asked video also in partner stream):', dict(pres))
print('\n## duplicates: the same question in two streams')
cq=collections.Counter(i[1] for i in ids)
for b,p in (('2048',''),('2048','del_')):
    hard=[i for i in ids if rt(V,i,'qonly')==0 and rt(V,i,f'{p}none_{b}')==0]
    oo=[i for i in hard if rt(V,i,f'{p}own_{b}')==1 and rt(V,i,f'{p}other_{b}')==0]; xo=[i for i in hard if rt(V,i,f'{p}own_{b}')==0 and rt(V,i,f'{p}other_{b}')==1]
    print(b,p or 'keep','hard',len(hard),'unique ids',len({i[1] for i in hard}))
    for i in oo+xo:
        r=V[i]; q=QF[i[1]]
        print('  ', 'OWN-ONLY' if i in oo else 'OTHER-ONLY', i, 'stem',r['stem'],'is_target',r['is_target'],'dup',cq[i[1]],'whole',r['whole'],'type',q['type'],'dist',r['dist'],'relpos',None if r['relpos'] is None else round(r['relpos'],2),'mean right',rt(G,i,f'{p}mean_{b}'),'zero right',rt(G,i,f'{p}zero_{b}'),'8K own/other',rt(V,i,f'{p}own_8192'),rt(V,i,f'{p}other_8192'),'8K none',rt(V,i,f'{p}none_8192'))
    # dedup count: keep one row per question id (first stream)
    seen=set(); a=c=0
    for i in hard:
        if i[1] in seen: continue
        seen.add(i[1]); a+=(i in oo); c+=(i in xo)
    print('  dedup by question id: own-only',a,'other-only',c)
print('\n## gains by question type (2K keep): right counts none/own/other/mean over 250 rows')
T=collections.defaultdict(lambda: np.zeros(5,int))
for i in ids:
    ty=QF[i[1]]['type'].split('/')[0]; T[ty]+=np.array([1,rt(V,i,'none_2048'),rt(V,i,'own_2048'),rt(V,i,'other_2048'),rt(G,i,'mean_2048')])
for k,v in sorted(T.items(), key=lambda x:-x[1][0]): print(' ',k,'n',v[0],'none',v[1],'own',v[2],'other',v[3],'mean',v[4])
print('\n## longest-option heuristic')
for k,Q in (('qonly',V),('none_2048',V),('own_2048',V),('other_2048',V),('mean_2048',G),('zero_2048',G)):
    n=0; m=0
    for i in ids:
        op=QF[i[1]]['options']; L=[len(o) for o in op]; pr=int(np.argmax(Q[i]['lg'][k])); n+= (L[pr]==max(L)); 
    print(' ',k,'pred is a longest option',n)
print('  gt is a longest option', sum(len(QF[i[1]]['options'][QF[i[1]]['gt']])==max(len(o) for o in QF[i[1]]['options']) for i in ids))
print('\n## leakage')
trs=set(pc['stem'] for s in TR for pc in s['pieces']); trq=set(q['id'] for s in TR for q in s['qs'])
vq=set(i[1] for i in ids); print('val pieces stems',len(pin_val),'also in training streams',len(pin_val&trs),'| val q ids',len(vq),'in training qs',len(vq&trq),'| split of val qs',collections.Counter(QF[q]['split'] for q in vq))
partners=set(VS[t]['partner'] for t in PK); pst=set(pc['stem'] for t in partners for pc in VS[t]['pieces']); print('partner-stream stems',len(pst),'in training',len(pst&trs))
print('val targets that are training targets', len(set(PK)&set(s['target'] for s in TR)))

