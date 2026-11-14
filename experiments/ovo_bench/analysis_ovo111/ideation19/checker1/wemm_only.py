
from cm import *
LV=np.array([LVB['q'][q]['video'] for q in LQ])
for dm in (False,True):
    for which in ('Wo','Wx'):
        k=[];k43=0
        for q in LQ:
            d=LVB['q'][q]; W=LVB['videos'][d['video']][which].astype(np.float32); W=W-W.mean(0) if dm else W
            z=(nrm(W)@nrm(d['O']).T).max(0); k.append(int(np.argmax(z)==d['gt']))
        k=np.array(k); print(f'WeMM 单独作答（所有 30 秒段取最大）去本视频均值={dm} 段={which}: {k.sum()}/314  KEY43 {k[[LQ.index(q) for q in KEY43]].sum()}/43')

