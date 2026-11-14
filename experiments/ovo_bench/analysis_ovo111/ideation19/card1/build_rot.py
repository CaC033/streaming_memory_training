
import json, os, sys, re, collections, hashlib, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=B+'/analysis_ovo111/ideation19/card1'; RD=B+'/data/vmt/rot19'
PHASE=sys.argv[1]; TAU_TXT=float(sys.argv[2]) if len(sys.argv)>2 else 1.0; MAX_USE=int(sys.argv[3]) if len(sys.argv)>3 else 1
SUB=sys.argv[4] if len(sys.argv)>4 else ''
nrm=lambda x: x/np.linalg.norm(x,axis=-1,keepdims=True)
QF={x['id']:x for x in json.load(open(B+'/data/vmt/qa_final.json'))}
FILES=('streams_train_askall.json','streams_train_extra.json'); ST={f:json.load(open(B+'/data/vmt/'+f)) for f in FILES}
def tiles(pc):
    f=f"{B}/results/r106/tiles/{pc['stem']}.npz" if pc['source']=='Panda-70M' else f"{B}/results/r111/tiles/{pc['stem']}.npz"
    return np.load(f)['tile'].astype(np.float32)[:pc['nseg']]
z=np.load(OD+'/ans_vec.npz'); AID=list(z['ids']); AV=nrm(z['E'].astype(np.float32)); AIX={i:k for k,i in enumerate(AID)}
TYPES={'action/action-recognition/mc':'Which of these actions is performed in the video?','action/action-sequence/mc':'Which of these happens in the video?',
       'temporality/temporal-perception/mc':'Which of these happens in the video?','temporality/temporal-order/mc':'Which of these sequences happens in the video?'}
BAD_START=('he ','she ','it ','they ','his ','her ','their ','its ','to ','because ','yes','no ','no,','them ','this ','that ','these ','those ')
def selfcontained(a):
    s=a.strip().lower(); return len(s.split())>=3 and not s.startswith(BAD_START)
# instances
INST=collections.defaultdict(list); SW={}
for f in FILES:
    for si,s in enumerate(ST[f]):
        W=nrm(np.concatenate([tiles(pc) for pc in s['pieces']])); SW[(f,si)]=W
        for q in s['qs']: INST[q['id']].append((f,si,q))
ids=list(INST)
yn=lambda x: any(re.split(r'[ ,.]',o.strip().lower())[0] in ('yes','no') for o in x['options'])
chlong=lambda x: int(np.argmax([len(o) for o in x['options']])==x['gt'])
if PHASE=='weights':
    rows=[]
    for i in ids:
        x=QF[i]
        for (f,si,q) in INST[i]: rows.append(dict(id=i,f=f,si=si,L=chlong(x),YN=int(yn(x)),Y=int(yn(x) and x['options'][x['gt']].strip().lower().startswith('yes'))))
    L=np.array([r['L'] for r in rows]); YN=np.array([r['YN'] for r in rows]); Y=np.array([r['Y'] for r in rows]); w=np.ones(len(rows))
    print('instances',len(rows),'longest-correct %d (%.3f)'%(L.sum(),L.mean()),'yes/no questions',YN.sum(),'answer yes',Y.sum(),'answer no',(YN&(1-Y)).sum())
    for it in range(50):
        sL=(w*L).sum()/w.sum(); w=np.where(L==1,w*0.25/sL,w*0.75/(1-sL))
        m=YN==1; sY=(w*Y)[m].sum()/w[m].sum(); w=np.where(m&(Y==1),w*0.5/sY,np.where(m&(Y==0),w*0.5/(1-sY),w))
    w*=len(w)/w.sum(); ess=w.sum()**2/(w**2).sum()
    print('after raking: longest-correct share %.3f, yes share among yes/no %.3f, weight min %.3f max %.3f, effective sample size %.0f of %d'%((w*L).sum()/w.sum(),(w*Y)[YN==1].sum()/w[YN==1].sum(),w.min(),w.max(),ess,len(w)))
    cells=collections.defaultdict(list)
    for r,wi in zip(rows,w): cells[(r['L'],r['YN'],r['Y'])].append(wi)
    for k,v in sorted(cells.items()): print('  cell longest=%d yes/no=%d yes=%d: n=%d weight=%.3f'%(k[0],k[1],k[2],len(v),v[0]))
    per={}
    for r,wi in zip(rows,w): per[r['id']]=round(float(wi),5)   # weight depends only on the question, identical across its instances
    os.makedirs(RD,exist_ok=True); json.dump(dict(note='per-question loss weight for the reweighted arm (longest-correct 25%, yes/no 50/50 among yes/no questions); raking over the 4,966 question instances of streams_train_askall + streams_train_extra; mean 1 over instances',weights=per),open(RD+'/weights_rebal.json','w'))
    print('wrote',RD+'/weights_rebal.json',len(per)); sys.exit()
pool={t:[] for t in TYPES}; drop=collections.Counter()
for i in ids:
    x=QF[i]
    if x['fmt']!='mc': drop['not mc']+=1; continue
    if x['type'] not in TYPES: drop['type not in rotation list']+=1; continue
    a=x['options'][x['gt']]
    if not selfcontained(a): drop['answer not self-contained']+=1; continue
    if i not in AIX: drop['no vector']+=1; continue
    pool[x['type']].append(i)
print('pool by type',{t:len(v) for t,v in pool.items()},'dropped',dict(drop))
def evtiles(i):
    f,si,q=INST[i][0]; return SW[(f,si)][q['ev_segs']]
if PHASE=='stats':
    rng=np.random.default_rng(0)
    for t,L in pool.items():
        if len(L)<2: continue
        P=AV[[AIX[i] for i in L]]; Cm=P@P.T; iu=np.triu_indices(len(L),1); v=Cm[iu]
        print(t,'answer-pair text cos percentiles 50/90/99/99.9: %.3f %.3f %.3f %.3f'%tuple(np.percentile(v,[50,90,99,99.9])))
        o=np.argsort(-v)
        for qq in (0,5,20,60,150,400):
            if qq<len(o): a_,b_=iu[0][o[qq]],iu[1][o[qq]]; print('   rank %d cos %.3f | %s || %s'%(qq,v[o[qq]],QF[L[a_]]['options'][QF[L[a_]]['gt']][:70],QF[L[b_]]['options'][QF[L[b_]]['gt']][:70]))
    sys.exit()
# PHASE build
rng=np.random.default_rng(19); use=collections.Counter(); groups=[]; tried=collections.Counter(); fails=collections.Counter()
for t,L in pool.items():
    stem=lambda i: QF[i]['stem']
    for attempt in range(60000):
        cand=[i for i in L if use[i]<MAX_USE]
        if len(set(map(stem,cand)))<4: break
        pick=[];seen=set()
        for j in rng.permutation(len(cand)):
            i=cand[j]
            if stem(i) in seen: continue
            pick.append(i); seen.add(stem(i))
            if len(pick)==4: break
        if len(pick)<4: break
        tried[t]+=1
        A=AV[[AIX[i] for i in pick]]
        T=A@A.T; np.fill_diagonal(T,-1)
        if T.max()>=TAU_TXT: fails['text: another answer too similar']+=1; continue
        S=np.array([(evtiles(pick[k])@A.T).max(0) for k in range(4)])
        if not (all(S[k,k]>np.delete(S[k],k).max() for k in range(4)) and all(S[j,j]>np.delete(S[:,j],j).max() for j in range(4))): fails['card filter (evidence tiles)']+=1; continue
        amb=False
        for k in range(4):
            for (f,si,q) in INST[pick[k]]:
                M=(SW[(f,si)]@A.T).max(0)
                if any(M[j]>=S[k,k] for j in range(4) if j!=k): amb=True; break
            if amb: break
        if amb: fails['whole stream: a foreign answer fits some moment of the stream']+=1; continue
        for i in pick: use[i]+=1
        groups.append(dict(type=t,members=pick,S=S.round(4).tolist(),text_cos_max=round(float(T.max()),4)))
        if attempt>20000 and len(groups)==0: break
print('attempts by type',dict(tried),'rejections',dict(fails))
cnt=collections.Counter(g['type'] for g in groups); print('groups',len(groups),dict(cnt),'distinct questions used',len(use),'max use',MAX_USE)
qplus=[];rq={}
for gi,g in enumerate(groups):
    opts=[QF[i]['options'][QF[i]['gt']].strip() for i in g['members']]
    for k,i in enumerate(g['members']):
        x=QF[i]; nid=f'rot19_{gi:04d}_{k}'
        e={kk:x[kk] for kk in ('source','video','yid','stem','path','nC','whole','ev','split','sep','two_digit') if kk in x}
        e.update(id=nid,type=x['type'],fmt='mc',question=TYPES[g['type']],options=opts,gt=k,rot_group=gi,rot_src=i,stem_orig=x.get('stem_orig'))
        qplus.append(e); rq[i]=rq.get(i,[])+[nid]
nins=0; out={}
for f in FILES:
    S2=json.loads(json.dumps(ST[f]))
    for s in S2:
        add=[]
        for q in s['qs']:
            for nid in rq.get(q['id'],[]): add.append(dict(q,id=nid,rot=1)); nins+=1
        s['qs']=s['qs']+add
    out[f]=S2
longest=np.mean([int(np.argmax([len(o) for o in e['options']])==e['gt']) for e in qplus]) if qplus else 0
print('rotation questions',len(qplus),'added question instances in streams',nins,'(original 4,966); longest-correct share among rotation questions %.3f'%longest)
if PHASE=='write':
    RD=RD+('/'+SUB if SUB else ''); os.makedirs(RD,exist_ok=True)
    allq=list(QF.values())+qplus
    json.dump(allq,open(RD+'/qa_final_plus_rot.json','w'))
    json.dump(qplus,open(RD+'/qa_rot.json','w'))
    for f in FILES: json.dump(out[f],open(RD+'/'+f.replace('.json','_rot.json'),'w'))
    json.dump(dict(tau_txt=TAU_TXT,max_use=MAX_USE,seed=19,generic_questions=TYPES,groups=groups),open(RD+'/groups.json','w'))
    for fn in sorted(os.listdir(RD)): print(fn, os.path.getsize(RD+'/'+fn), hashlib.md5(open(RD+'/'+fn,'rb').read()).hexdigest()[:10])


if PHASE=='write':
    for g in groups[:400:80]:
        print('EXAMPLE',g['type'],'|',TYPES[g['type']]); 
        for k,i in enumerate(g['members']): print('   ',k,QF[i]['options'][QF[i]['gt']][:80],'  <- video',QF[i]['stem'],' orig q:',QF[i]['question'][:70])
