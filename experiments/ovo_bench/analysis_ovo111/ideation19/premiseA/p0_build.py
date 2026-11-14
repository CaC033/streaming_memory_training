
import json, glob, numpy as np, csv, os, pickle
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=B+'/analysis_ovo111/ideation19/premiseA'
nrm=lambda x: x/np.linalg.norm(x,axis=-1,keepdims=True)
QF={x['id']:x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
VS=json.load(open(f'{B}/data/vmt/streams_val2.json')); BYV={s['target']:s for s in VS}
def tiles(pc):
    f=f"{B}/results/r106/tiles/{pc['stem']}.npz" if pc['source']=='Panda-70M' else f"{B}/results/r111/tiles/{pc['stem']}.npz"
    return np.load(f)['tile'].astype(np.float32)[:pc['nseg']]
W_of=lambda s: np.concatenate([tiles(pc) for pc in s['pieces']])
def by_prop(Wp,nT): return Wp[np.minimum(np.floor(np.arange(nT)*len(Wp)/nT).astype(int),len(Wp)-1)]
TX={}
def opts_vec(stem,qid):
    if stem not in TX:
        z=np.load(f'{B}/results/r111/text/{stem}.npz'); TX[stem]=(dict((i,j) for j,i in enumerate(z['ids'])), np.concatenate([[0],np.cumsum(z['nopt'])]), z['tqo'].astype(np.float32))
    ix,off,tqo=TX[stem]; j=ix[qid]; return tqo[off[j]:off[j+1]]
csvV={}
for r in csv.DictReader(open(f'{B}/analysis_ovo111/read_raw/val150_perq_aug.csv')):
    if r['id'] not in csvV or r['is_target']=='1': csvV[r['id']]=r
VAL={'W':{},'partner':{},'Q':[]}
for f in sorted(glob.glob(f'{B}/results/r112/run/*.jsonl')):
    L=[json.loads(l) for l in open(f)]; st=[r for r in L if r['kind']=='stream'][0]; t=st['target']; s=BYV[t]
    VAL['W'][t]=W_of(s); 
    for q in [r for r in L if r['kind']=='q']:
        VAL['Q'].append(dict(id=q['id'],stream=t,stem=q['stem'],is_target=q['is_target'],gt=q['gt'],ev=q['ev_segs'],lg=q['lg'],O=opts_vec(q['stem'],q['id']),
            options=QF[q['id']]['options'],type=QF[q['id']]['type'],question=QF[q['id']]['question']))
# partner from r111 val stream rows
for f in glob.glob(f'{B}/results/r111/train/val_step150/*.jsonl'):
    for l in open(f):
        r=json.loads(l)
        if r['kind']=='stream': VAL['partner'][r['target']]=r['partner']
for t,p in VAL['partner'].items():
    if p not in VAL['W']: VAL['W'][p]=W_of(BYV[p])
# dedupe
seen={}
for q in sorted(VAL['Q'],key=lambda q:-q['is_target']): seen.setdefault(q['id'],q)
VAL['Q']=list(seen.values())
for q in VAL['Q']:
    c=csvV[q['id']]; q['b34']=int(c['keep2_own']=='0' and c['own_ev_top1']=='1'); q['csv_keep2_own']=int(c['keep2_own']); q['own_ev_top1']=int(c['own_ev_top1'])
print('val q',len(VAL['Q']),'streams W',len(VAL['W']),'b34',sum(q['b34'] for q in VAL['Q']), 'nopt', sorted(set(len(q['options']) for q in VAL['Q'])))
# LVBench
QA={x['id']:x for x in map(json.loads,open(f'{B}/data/lvb_full_stream.jsonl'))}; VALL=json.load(open(f'{B}/data/qsel51.json'))['videos']
TL=f'{B}/results/r101/r83v/v'
clip={}
for f in glob.glob(B+"/results/r101/ab/*.jsonl"):
    for line in open(f):
        d=json.loads(line)
        if d.get("kind")!="q" or "ev1" not in d["lg"]: continue
        clip[d['id']]=int(int(np.argmax(d["lg"]["ev1"]))==d["gt"])
LV={'T':{},'W':{},'gf':{},'gl':{},'other':{},'Q':[]}
for v in VALL:
    z=np.load(f'{TL}/{v}.npz'); A=np.load(f'{B}/results/r111/lvb/{v}.att.npz')
    LV['T'][v]=z['tiles']; LV['W'][v]=z['tile'].astype(np.float32); LV['gf'][v]=A['groups_first']; LV['gl'][v]=A['groups_last']
    rows=[json.loads(l) for l in open(f'{B}/results/r111/lvb/{v}.jsonl')]; LV['other'][v]=[r for r in rows if r['kind']=='video'][0]['other']
    qix={int(q):i for i,q in enumerate(z['qids'])}; T=z['tiles']; gf,gl=A['groups_first'],A['groups_last']; gs=T[gf,0]; ge=T[gl,1]
    for q in [r for r in rows if r['kind']=='q']:
        x=QA[q['id']]; a,b=x['ev_a'],x['ev_b']
        hit=np.where((gs<=b)&(ge>a))[0]
        if len(hit)==0: hit=np.array([int(np.argmin(np.abs((gs+ge)/2-(a+b)/2)))])
        h30=np.where((T[:,0]<=b)&(T[:,1]>a))[0]
        if len(h30)==0: h30=np.array([int(np.argmin(np.abs(T.mean(1)-(a+b)/2)))])
        LV['Q'].append(dict(id=q['id'],video=v,gt=x['gt'],lg=q['lg'],O=z['tqo'][qix[q['id']]].astype(np.float32),options=x['options'],task=x['task'],question=x['question'],
            hit=hit,h30=h30,clip=clip.get(q['id'])))
for q in LV['Q']: assert LV['other'][q['video']]==VALL[(VALL.index(q['video'])+1)%20]
print('lvb q',len(LV['Q']),'clip n',sum(q['clip'] is not None for q in LV['Q']),'nopt',sorted(set(len(q['options']) for q in LV['Q'])), 'O shape', LV['Q'][0]['O'].shape)
pickle.dump(dict(VAL=VAL,LV=LV),open(OD+'/data.pkl','wb'))

