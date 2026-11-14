
import pickle, numpy as np, collections
OD='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/checker1'
DD=pickle.load(open(OD+'/data.pkl','rb')); VAL=DD['VAL']; LVB=DD['LVB']
nrm=lambda x: x/np.linalg.norm(x,axis=-1,keepdims=True)
right=lambda lg,gt: int(int(np.argmax(lg))==gt)
LQ=sorted(LVB['q']); VQ=sorted(VAL['q'])
def lvb_w30(q):
    v=LVB['videos'][LVB['q'][q]['video']]; O=nrm(LVB['q'][q]['O']); Wo=nrm(v['Wo'].astype(np.float32)[LVB['q'][q]['ev30']]); return int(np.argmax((Wo@O.T).max(0))==LVB['q'][q]['gt'])
KEY43=[q for q in LQ if right(LVB['q'][q]['lg']['own'],LVB['q'][q]['gt'])==0 and lvb_w30(q)==1 and LVB['q'][q]['clip']==1]
def val_wev(q):
    d=VAL['q'][q]; Wo=nrm(VAL['streams'][d['stream']]['Wo'].astype(np.float32)); O=nrm(d['O']); return int(np.argmax((Wo[d['ev']]@O.T).max(0))==d['gt'])
VAL34=[q for q in VQ if right(VAL['q'][q]['lgv']['own_2048'],VAL['q'][q]['gt'])==0 and val_wev(q)==1]
LVBNOREAD54=[q for q in LQ if right(LVB['q'][q]['lg']['carved_none'],LVB['q'][q]['gt'])==1 and right(LVB['q'][q]['lg']['own'],LVB['q'][q]['gt'])==0]
def boot(diff, clus, n=4000, seed=0):
    # diff: per-question array; clus: cluster label per question; returns sum and 95% CI of sum by cluster bootstrap
    rng=np.random.default_rng(seed); diff=np.asarray(diff,float); cl=np.asarray(clus); u=np.unique(cl); idx={k:np.where(cl==k)[0] for k in u}
    s=[]
    for _ in range(n):
        pick=rng.choice(u,len(u)); s.append(sum(diff[idx[k]].sum() for k in pick))
    return diff.sum(), np.percentile(s,2.5), np.percentile(s,97.5)
def fmt(t): return f"{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]"

