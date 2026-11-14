
exec(open('f5.py').read().split("print('\\n| 写入方式")[0])
def sem(idx_list, O):  # option score = max over retrieved phrases of text-text cosine
    idx=np.unique(np.concatenate(idx_list)); return (Vn[idx]@nrm(O).T).max(0)
print('\n| 写入方式 | 段 | 证据段短语-选项文字语义匹配 答对 LVB314 | KEY43 | 全部段短语语义匹配 LVB314 | KEY43 |')
for mode,al in (('raw',0.0),('card',0.01)):
    for which in ('Wo','Wx'):
        a=b=c_=e=0
        for q in LQ:
            d=LVB['q'][q]; P=R[(d['video'],which,mode,al)]; gt=d['gt']
            s1=sem([P[t] for t in d['ev30']],d['O']); ok1=int(np.argmax(s1)==gt)
            # all segments: per option max over segments of max over phrases
            s2=np.max(np.stack([ (Vn[P[t]]@nrm(d['O']).T).max(0) for t in range(len(P))]),0); ok2=int(np.argmax(s2)==gt)
            a+=ok1; c_+=ok2
            if q in KEY43: b+=ok1; e+=ok2
        print(f'| {mode} α={al} | {"本视频" if which=="Wo" else "别的视频同槽位"} | {a} | {b} | {c_} | {e} |')

