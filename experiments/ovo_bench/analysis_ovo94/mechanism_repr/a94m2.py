
import json, glob, numpy as np, pandas as pd
exec(open('analysis_ovo94/mechanism_repr/a94m.py').read().split('# =================== r88')[0])
Q91,V91=rd('results/r91/lvb/v')
O=[]
for cond in ['A_side_untrained','A_side_trained','B_iso_untrained']:
    side=cond.startswith('A')
    rec=[]
    byv={}
    for x in Q91: byv.setdefault(x['video'],[]).append(x)
    for v,xs in byv.items():
        nC=xs[0]['nC']
        for src in ['own','other']:
            T,G=groups(v,nC,src,51 if side else 64); c=np.array([len(g['m']) for g in G])
            for j,l in enumerate(FULL):
                M=np.stack([np.repeat(np.array(x['att'][f'{cond}_{src}']['groups'][j])/np.sum(x['att'][f'{cond}_{src}']['groups'][j])/c,c) for x in xs])
                for qi,x in enumerate(xs):
                    loo=(M.sum(0)-M[qi])/(len(xs)-1); evt=evt_of(T,x['id']); pos=np.zeros(len(T),bool); pos[list(evt)]=True
                    uni=pos.mean()
                    rec.append(dict(id=x['id'],video=v,src=src,l=l,uni=uni,r_loo=np.corrcoef(M[qi],loo)[0,1],auc=auc(M[qi],pos),rauc=auc(M[qi]-loo,pos)))
    d=pd.DataFrame(rec); d=d[d.uni<0.5]
    O.append(f'## {cond}（均匀值<0.5 的题，{d.id.nunique()} 题）')
    for l in FULL:
        a=d[(d.l==l)&(d.src=='own')]; b=d[(d.l==l)&(d.src=='other')].set_index('id').loc[a.id]
        O.append(f'第{l}层：与同视频其他题平均分布的相关>0.9 的题 {int((a.r_loo>0.9).sum())}；证据 AUC>0.6 本视频 {int((a.auc>0.6).sum())} / 别的视频 {int((b.auc>0.6).sum())}；去掉共同成分后 AUC>0.6 本视频 {int((a.rauc>0.6).sum())} / 别的视频 {int((b.rauc>0.6).sum())}；本视频去共同成分 AUC 高于别的视频的题 {int((a.rauc.values>b.rauc.values).sum())}')
    for grp,ls in [('第3/7/11/15层',[3,7,11,15]),('第19/23/27/31层',[19,23,27,31])]:
        a=d[(d.src=='own')&d.l.isin(ls)].groupby('id')[['rauc','auc','r_loo']].mean(); b=d[(d.src=='other')&d.l.isin(ls)].groupby('id')[['rauc','auc']].mean().loc[a.index]
        vid=d[(d.src=='own')&d.l.isin(ls)].groupby('id').video.first().loc[a.index]
        t=boot(a.rauc.values-b.rauc.values,vid.values); t2=boot(a.rauc.values-0.5,vid.values)
        O.append(f'  {grp} 平均：去共同成分 AUC 本视频 {a.rauc.mean():.3f} / 别的视频 {b.rauc.mean():.3f}；本视频−0.5 {fm(t2)}；本视频−别的视频 {fm(t)}；与同视频其他题平均分布相关的中位 {a.r_loo.median():.3f}')
open('analysis_ovo94/mechanism_repr/a94m2_out.md','w').write('\n'.join(O)+'\n'); print('\n'.join(O))

