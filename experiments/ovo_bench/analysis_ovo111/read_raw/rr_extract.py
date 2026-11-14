
import json, glob, numpy as np, csv, os
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=f'{B}/analysis_ovo111/read_raw'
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
        z=np.load(f'{B}/results/r111/text/{stem}.npz'); TX[stem]=(dict((i,j) for j,i in enumerate(z['ids'])), np.concatenate([[0],np.cumsum(z['nopt'])]), z['tqo'].astype(np.float32), z['tq'].astype(np.float32))
    ix,off,tqo,tq=TX[stem]; j=ix[qid]; return nrm(tqo[off[j]:off[j+1]]), nrm(tq[j])
def rankinfo(C,gt):
    # C: nseg x nopt cos; return top1 (correct highest), margin correct-best wrong
    b=C.max(0); w=np.delete(b,gt).max(); return int(b[gt]>w), float(b[gt]-w), int(np.argmax(b))
right=lambda lg,gt: int(int(np.argmax(lg))==gt)
marg=lambda lg,gt: float(lg[gt]-max(v for k,v in enumerate(lg) if k!=gt))
rows=[]
for f in sorted(glob.glob(f'{B}/results/r111/train/val_step150/*.jsonl')):
    L=[json.loads(l) for l in open(f)]; st=[r for r in L if r['kind']=='stream'][0]
    s=BYV[st['target']]; Wo=nrm(W_of(s)); Wx=nrm(by_prop(W_of(BYV[s['partner']]),s['nT']))
    D={r['id']:r for r in map(json.loads,open(f.replace('val_step150','diag_step150'))) if r['kind']=='q'}
    for q in [r for r in L if r['kind']=='q']:
        x=QF[q['id']]; O,tq=opts_vec(q['stem'],q['id']); gt=q['gt']; assert gt==x['gt']
        Co=Wo@O.T; Cx=Wx@O.T; ev=q['ev_segs']
        r=dict(set='val',id=q['id'],stream=s['target'],stem=q['stem'],is_target=q['is_target'],type=x['type'],whole=q['whole'],dist=q['dist'],relpos=q['relpos'],nev=len(ev),nT=s['nT'],gt=gt,
               question=x['question'],options=' | '.join(x['options']),qonly=right(q['lg']['qonly'],gt),blind=q.get('blind'))
        r['own_ev_top1'],r['own_ev_m'],_=rankinfo(Co[ev],gt); r['oth_ev_top1'],r['oth_ev_m'],_=rankinfo(Cx[ev],gt)
        r['own_all_top1'],r['own_all_m'],_=rankinfo(Co,gt); r['oth_all_top1'],r['oth_all_m'],_=rankinfo(Cx,gt)
        # rank of best evidence segment among all segments for the correct option (1 = an evidence segment is the closest segment)
        cg=Co[:,gt]; r['ev_rank_gt']=int(1+(cg>cg[ev].max()).sum())
        qs=Wo@tq; r['ev_rank_q']=int(1+(qs>qs[ev].max()).sum())
        for b in ('2048','8192'):
            for c,p in (('keep',''),('del','del_')):
                k=f'{c}{b[0]}'
                for rd in ('none','own','other'):
                    lg=q['lg'][f'{p}{rd}_{b}']; r[f'{k}_{rd}']=right(lg,gt); r[f'{k}_{rd}_m']=round(marg(lg,gt),4); r[f'{k}_{rd}_pred']=int(np.argmax(lg))
                d=D[q['id']]['lg']
                for rd in ('none','own','other','mean','zero'):
                    lg=d[f'{p}{rd}_{b}']; r[f'd{k}_{rd}']=right(lg,gt); r[f'd{k}_{rd}_m']=round(marg(lg,gt),4)
        rows.append(r)
with open(f'{OD}/val150_perq.csv','w',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('val rows',len(rows), 'own_all_top1',sum(r['own_all_top1'] for r in rows))
# LVBench
QA={x['id']:x for x in map(json.loads,open(f'{B}/data/lvb_full_stream.jsonl'))}; VALL=json.load(open(f'{B}/data/qsel51.json'))['videos']
TL=f'{B}/results/r101/r83v/v'; lr=[]
a108={}
for x in csv.DictReader(open(f'{B}/results/r108/a108_perq.csv')):
    if x['set']=='lvb': a108[(int(x['qid']),x['storage'])]=x
for v in VALL:
    z=np.load(f'{TL}/{v}.npz'); T=z['tiles']; nT=len(T); u=VALL[(VALL.index(v)+1)%len(VALL)]; zu=np.load(f'{TL}/{u}.npz')
    Wo=z['tile'].astype(np.float32); Wx=zu['tile'].astype(np.float32)[np.arange(nT)%len(zu['tile'])]
    A=np.load(f'{B}/results/r111/lvb/{v}.att.npz'); gf,gl=A['groups_first'],A['groups_last']
    Go=nrm(np.stack([Wo[a:b+1].mean(0) for a,b in zip(gf,gl)])); Gx=nrm(np.stack([Wx[a:b+1].mean(0) for a,b in zip(gf,gl)]))
    gs=T[gf,0]; ge=T[gl,1]; Wo_=nrm(Wo); Wx_=nrm(Wx)
    QR={r['id']:r for r in map(json.loads,open(f'{B}/results/r111/lvb/{v}.jsonl')) if r['kind']=='q'}
    Q7={r['id']:r for r in map(json.loads,open(f'{B}/results/r107/lvb/{v}.jsonl')) if r['kind']=='q'} if os.path.exists(f'{B}/results/r107/lvb/{v}.jsonl') else {}
    qix={int(q):i for i,q in enumerate(z['qids'])}
    for qid,q in QR.items():
        x=QA[qid]; gt=x['gt']; O=nrm(z['tqo'][qix[qid]].astype(np.float32)); tq=nrm(z['tq'][qix[qid]].astype(np.float32)); a,b=x['ev_a'],x['ev_b']
        hit=np.where((gs<=b)&(ge>a))[0]
        if len(hit)==0: hit=np.array([int(np.argmin(np.abs((gs+ge)/2-(a+b)/2)))])
        h30=np.where((T[:,0]<=b)&(T[:,1]>a))[0]
        if len(h30)==0: h30=np.array([int(np.argmin(np.abs(T.mean(1)-(a+b)/2)))])
        Co=Go@O.T; Cx=Gx@O.T; C30=Wo_@O.T; C30x=Wx_@O.T
        r=dict(set='lvb',id=qid,video=v,task=x['task'],gt=gt,ev_a=a,ev_b=b,dur=x['duration'],evpos=round(((a+b)/2)/x['duration'],3),nG=len(gf),nev=len(hit),
               ev_grp_size=round(float(np.mean([gl[i]-gf[i]+1 for i in hit])),2),question=x['question'],options=' | '.join(x['options']))
        r['own_ev_top1'],r['own_ev_m'],_=rankinfo(Co[hit],gt); r['oth_ev_top1'],r['oth_ev_m'],_=rankinfo(Cx[hit],gt)
        r['own_all_top1'],r['own_all_m'],_=rankinfo(Co,gt); r['oth_all_top1'],r['oth_all_m'],_=rankinfo(Cx,gt)
        r['own30_ev_top1'],_,_=rankinfo(C30[h30],gt); r['oth30_ev_top1'],_,_=rankinfo(C30x[h30],gt)
        cg=Co[:,gt]; r['ev_rank_gt']=int(1+(cg>cg[hit].max()).sum()); qs=Go@tq; r['ev_rank_q']=int(1+(qs>qs[hit].max()).sum())
        k=a108.get((qid,'30s_merged')); r['a108_K_own']=int(float(k['K_own'])) if k else -1; r['a108_U1_own']=int(float(k['U1_own'])) if k else -1
        for rd in ('qonly','base','carved_none','own','other','masked_none','masked_own','masked_other'):
            lg=q['lg'][rd]; r[rd]=right(lg,gt); r[rd+'_m']=round(marg(lg,gt),4); r[rd+'_pred']=int(np.argmax(lg))
        for rd in ('carved_none','own','other'):
            if qid in Q7: lg=Q7[qid]['lg'][rd]; r['r107_'+rd]=right(lg,gt)
        lr.append(r)
with open(f'{OD}/lvb_perq.csv','w',newline='') as fh:
    keys=list(dict.fromkeys(k for r in lr for k in r)); w=csv.DictWriter(fh,fieldnames=keys); w.writeheader(); w.writerows(lr)
import collections
print('lvb rows',len(lr),'own_ev',sum(r['own_ev_top1'] for r in lr),'oth_ev',sum(r['oth_ev_top1'] for r in lr),'own_all',sum(r['own_all_top1'] for r in lr),'a108K',sum(r['a108_K_own'] for r in lr),'a108U1',sum(r['a108_U1_own'] for r in lr),'agreeK',sum(r['a108_K_own']==r['own_ev_top1'] for r in lr))
print('lvb tot own/other/none', sum(r['own'] for r in lr), sum(r['other'] for r in lr), sum(r['carved_none'] for r in lr), 'r107', sum(r.get('r107_own',0) for r in lr), sum(r.get('r107_other',0) for r in lr))

