
import json, glob, numpy as np, os, pickle
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=B+'/analysis_ovo111/ideation19/checker1'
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
        z=np.load(f'{B}/results/r111/text/{stem}.npz'); TX[stem]=(dict((i,j) for j,i in enumerate(z['ids'])), np.concatenate([[0],np.cumsum(z['nopt'])]), z['tqo'].astype(np.float32), z['tq'].astype(np.float32))
    ix,off,tqo,tq=TX[stem]; j=ix[qid]; return tqo[off[j]:off[j+1]], tq[j]
VAL={'streams':{},'q':{}}
for f in sorted(glob.glob(f'{B}/results/r111/train/val_step150/*.jsonl')):
    L=[json.loads(l) for l in open(f)]; st=[r for r in L if r['kind']=='stream'][0]
    s=BYV[st['target']]; Wo=W_of(s); Wx=by_prop(W_of(BYV[s['partner']]),s['nT'])
    VAL['streams'][s['target']]=dict(Wo=Wo.astype(np.float16),Wx=Wx.astype(np.float16),nT=s['nT'])
    D={r['id']:r for r in map(json.loads,open(f.replace('val_step150','diag_step150'))) if r['kind']=='q'}
    f2=f'{B}/results/r112/run/{st["target"]}.jsonl'
    R2={r['id']:r for r in map(json.loads,open(f2)) if r['kind']=='q'} if os.path.exists(f2) else {}
    for q in [r for r in L if r['kind']=='q']:
        if q['id'] in VAL['q'] and VAL['q'][q['id']]['is_target']==1: continue
        x=QF[q['id']]; O,tq=opts_vec(q['stem'],q['id'])
        lg={k:np.array(v) for k,v in D[q['id']]['lg'].items()}
        lg2={k:np.array(v) for k,v in R2[q['id']]['lg'].items()} if q['id'] in R2 else {}
        VAL['q'][q['id']]=dict(stream=s['target'],is_target=q['is_target'],gt=q['gt'],ev=q['ev_segs'],options=x['options'],question=x['question'],type=x['type'],O=O,tq=tq,lg=lg,lg112=lg2,lgv={k:np.array(v) for k,v in q['lg'].items()},whole=q['whole'])
print('val q',len(VAL['q']),'streams',len(VAL['streams']), 'with r112', sum(1 for v in VAL['q'].values() if v['lg112']))
QA={x['id']:x for x in map(json.loads,open(f'{B}/data/lvb_full_stream.jsonl'))}; VALL=json.load(open(f'{B}/data/qsel51.json'))['videos']
TL=f'{B}/results/r101/r83v/v'
clip={}
for f in glob.glob(B+"/results/r101/ab/*.jsonl"):
    for line in open(f):
        d=json.loads(line)
        if d.get("kind")!="q" or "ev1" not in d["lg"]: continue
        lg=d["lg"]["ev1"]; clip[int(d["id"])]=int(int(np.argmax(lg))==d["gt"])
LVB={'videos':{},'q':{}}
for v in VALL:
    z=np.load(f'{TL}/{v}.npz'); T=z['tiles']; nT=len(T); u=VALL[(VALL.index(v)+1)%len(VALL)]; zu=np.load(f'{TL}/{u}.npz')
    Wo=z['tile'].astype(np.float32); Wx=zu['tile'].astype(np.float32)[np.arange(nT)%len(zu['tile'])]
    A=np.load(f'{B}/results/r111/lvb/{v}.att.npz')
    LVB['videos'][v]=dict(Wo=Wo.astype(np.float16),Wx=Wx.astype(np.float16),T=T,gf=A['groups_first'],gl=A['groups_last'],gates=A['gates'],other=u)
    QR={r['id']:r for r in map(json.loads,open(f'{B}/results/r111/lvb/{v}.jsonl')) if r['kind']=='q'}
    qix={int(q):i for i,q in enumerate(z['qids'])}; aix={int(q):i for i,q in enumerate(A['qids'])}
    for qid,q in QR.items():
        x=QA[qid]; a,b=x['ev_a'],x['ev_b']
        h30=np.where((T[:,0]<=b)&(T[:,1]>a))[0]
        if len(h30)==0: h30=np.array([int(np.argmin(np.abs(T.mean(1)-(a+b)/2)))])
        gs=T[A['groups_first'],0]; ge=T[A['groups_last'],1]; hit=np.where((gs<=b)&(ge>a))[0]
        if len(hit)==0: hit=np.array([int(np.argmin(np.abs((gs+ge)/2-(a+b)/2)))])
        LVB['q'][qid]=dict(video=v,gt=x['gt'],task=x['task'],ev30=h30,evg=hit,options=x['options'],question=x['question'],O=z['tqo'][qix[qid]].astype(np.float32),tq=z['tq'][qix[qid]].astype(np.float32),
            lg={k:np.array(vv) for k,vv in q['lg'].items()},clip=clip.get(qid),att_own=A['grp_own'][aix[qid]] if qid in aix else None,att_other=A['grp_other'][aix[qid]] if qid in aix else None,dur=x['duration'])
print('lvb q',len(LVB['q']),'att',sum(1 for v in LVB['q'].values() if v['att_own'] is not None),'clip',sum(1 for v in LVB['q'].values() if v['clip'] is not None))
print('O shape',next(iter(LVB['q'].values()))['O'].shape)
pickle.dump(dict(VAL=VAL,LVB=LVB),open(OD+'/data.pkl','wb'))

