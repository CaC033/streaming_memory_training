
from cm import *
def hits(Q,set_,fn,k):
    h=0
    for q in Q:
        d=(LVB if set_=='lvb' else VAL)['q'][q]; W=(LVB['videos'][d['video']] if set_=='lvb' else VAL['streams'][d['stream']])['Wo'].astype(np.float32)
        ev=set((d['ev30'] if set_=='lvb' else np.array(d['ev'])).tolist()); top=fn(W,d)[:k]; h+=int(len(set(top.tolist())&ev)>0)
    return h
O_=lambda d: nrm(d['O'])
V={
 '原始余弦（正确选项）': lambda W,d: np.argsort(-(nrm(W)@O_(d)[d['gt']])),
 '段去本视频均值（正确选项）': lambda W,d: np.argsort(-(nrm(W-W.mean(0))@O_(d)[d['gt']])),
 '选项去中心（正确选项）': lambda W,d: np.argsort(-(nrm(W)@nrm(O_(d)-O_(d).mean(0))[d['gt']])),
 '两者都做=表达能力卡4（正确选项）': lambda W,d: np.argsort(-(nrm(W-W.mean(0))@nrm(O_(d)-O_(d).mean(0))[d['gt']])),
 '槽与寻址卡2 按题挑段（不看答案）': lambda W,d: np.argsort(-((lambda C: C.max(1)-C.mean(1))(nrm(W-W.mean(0))@nrm(O_(d)-O_(d).mean(0)).T)+nrm(W-W.mean(0))@nrm(d['tq']))),
 '问题文字余弦挑段（不看答案）': lambda W,d: np.argsort(-(nrm(W)@nrm(d['tq']))),
 '各选项原始余弦取最大挑段（不看答案）': lambda W,d: np.argsort(-((nrm(W)@O_(d).T).max(1))),
}
print('| 寻址方式 | KEY43 前1 | KEY43 前2 | KEY43 前4 | LVB314 前2 | LVB314 前4 | VAL34 前2 | 随机前2期望(LVB) |')
rnd=np.mean([min(1,2*len(LVB['q'][q]['ev30'])/len(LVB['videos'][LVB['q'][q]['video']]['Wo'])) for q in LQ])*314
for nm,fn in V.items():
    print(f"| {nm} | {hits(KEY43,'lvb',fn,1)} | {hits(KEY43,'lvb',fn,2)} | {hits(KEY43,'lvb',fn,4)} | {hits(LQ,'lvb',fn,2)} | {hits(LQ,'lvb',fn,4)} | {hits(VAL34,'val',fn,2)} | {rnd:.0f} |")

