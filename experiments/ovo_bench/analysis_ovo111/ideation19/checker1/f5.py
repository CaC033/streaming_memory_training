
from cm import *
import re, time
t0=time.time()
Z=np.load(OD+'/lib.npz'); V=Z['V'].astype(np.float32); TXT=Z['txt']; Vn=nrm(V); TM=V.mean(0)
STOP=set('the a an and or of to in on at for with from by is are was were be been being this that these those it its he she they them his her their there here what which who whom whose when where why how not no yes do does did has have had into onto over under up down out off than then also very just only some any all both each other another such same so as but if while about after before during between through again more most few many much can will would should could may might one two three first second last next video man woman person people someone something side front back top left right while being around using use uses used shown shows show seen see sees appears appear'.split())
W_=lambda s: set(w for w in re.findall(r'[a-z]+',s.lower()) if len(w)>=3 and w not in STOP)
LW=[W_(t) for t in TXT]; VOC=set().union(*LW)
cov=[len(W_(LVB['q'][q]['options'][LVB['q'][q]['gt']])&VOC)>0 for q in LQ]; covk=[len(W_(LVB['q'][q]['options'][LVB['q'][q]['gt']])&VOC)>0 for q in KEY43]
print(f'覆盖率: 正确选项至少一个实词在短语库词表里 LVB {sum(cov)}/314, KEY43 {sum(covk)}/43; 词表 {len(VOC)} 词, 短语 {len(TXT)} 条')
K=16
def retrieve(W,mode,alpha=0.0):
    if mode=='raw': S=nrm(W)
    else:  # card D: online stream mean removed, text mean added
        cs=np.cumsum(W,0)/np.arange(1,len(W)+1)[:,None]; S=nrm(W-cs+TM)
    C=S@Vn.T; out=[]; cnt=np.zeros(len(TXT))
    for t in range(len(W)):
        sc=C[t]-alpha*np.log1p(cnt); top=np.argpartition(-sc,K)[:K]; out.append(top); cnt[top]+=1
    return out
def words_of(idx): return set().union(*[LW[i] for i in idx])
def exp_correct(sc,gt):
    sc=np.asarray(sc,float); m=sc.max(); tie=np.where(sc==m)[0]; return (1.0/len(tie)) if gt in tie else 0.0
R={}
for v in LVB['videos']:
    vv=LVB['videos'][v]
    for which in ('Wo','Wx'):
        W=vv[which].astype(np.float32)
        for mode,al in (('raw',0.0),('card',0.0),('card',0.01),('card',0.03)):
            R[(v,which,mode,al)]=retrieve(W,mode,al)
print('检索用时',round(time.time()-t0,1))
print('\n| 写入方式 | 段 | 证据段短语：正确选项重合严格最多（LVB 314） | 同（KEY43） | 证据段短语作答期望答对 LVB | 全部段短语作答期望答对 LVB | KEY43 全部段 | 证据段短语含正确选项实词 KEY43 |')
for mode,al in (('raw',0.0),('card',0.0),('card',0.01),('card',0.03)):
    for which in ('Wo','Wx'):
        strict=0; strictk=0; ev_acc=0; all_acc=0; all_k=0; hitk=0
        for q in LQ:
            d=LVB['q'][q]; P=R[(d['video'],which,mode,al)]; ow=[W_(o) for o in d['options']]
            evw=words_of(np.concatenate([P[t] for t in d['ev30']]))
            ov=[len(w&evw) for w in ow]; gt=d['gt']; s_=int(ov[gt]>max(np.delete(ov,gt)))
            strict+=s_; ev_acc+=exp_correct(ov,gt)
            segw=[words_of(p) for p in P]; ova=[max(len(w&sw) for sw in segw) for w in ow]; all_acc+=exp_correct(ova,gt)
            if q in KEY43: strictk+=s_; all_k+=exp_correct(ova,gt); hitk+=int(len(ow[gt]&evw)>0)
        print(f'| {mode} α={al} | {"本视频" if which=="Wo" else "别的视频同槽位"} | {strict} | {strictk} | {ev_acc:.1f} | {all_acc:.1f} | {all_k:.1f} | {hitk} |')
# example
q=KEY43[0]; d=LVB['q'][q]; P=R[(d['video'],'Wo','card',0.01)]
print('\n例题',d['question'][:120],'| 正确:',d['options'][d['gt']]); print('证据段前16短语(card α=0.01):',[TXT[i] for i in P[d['ev30'][0]]][:16])
P=R[(d['video'],'Wo','raw',0.0)]; print('证据段前16短语(raw):',[TXT[i] for i in P[d['ev30'][0]]][:16])
print('用时',round(time.time()-t0,1))

