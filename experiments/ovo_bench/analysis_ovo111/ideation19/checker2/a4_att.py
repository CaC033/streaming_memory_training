
import pickle, numpy as np, json
OD='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/checker2'
F=pickle.load(open(OD+'/feat.pkl','rb')); V=F['val']; L=F['lvb']; gates=np.abs(F['gates'])
print('gates |g| per layer max/mean',gates.max(1).round(3).tolist(),gates.mean(1).round(3).tolist())
lq=list(L)
w30=np.array([int(np.argmax(L[q]['cos_own30'])==L[q]['gt']) for q in lq])
own_ok=np.array([int(np.argmax(L[q]['lg']['own'])==L[q]['gt']) for q in lq])
sub={'all':np.ones(len(lq),bool),'WeMM30-top1':w30==1,'own wrong & WeMM30-top1':(w30==1)&(own_ok==0)}
betas=[1,2,4,8,16,1e9]
def sharpen(a,b):
    if b>1e8: o=np.zeros_like(a); o[np.argmax(a)]=1; return o
    l=b*np.log(a+1e-30); l-=l.max(); e=np.exp(l); return e/e.sum()
for sn,mask in sub.items():
    idx=[i for i,m in enumerate(mask) if m]
    print(f'== subset {sn}: {len(idx)} q')
    # per (q,layer,head)
    for b in betas:
        evs=[];hit_top=[];chance=[];last=[];same=[];wtop=[];wtop_x=[];gw=[]
        for i in idx:
            d=L[lq[i]]; A=d['att_own']; X=d['att_oth']; G=A.shape[-1]; hit=d['hit']; gt=d['gt']
            Cg=np.array(d['Cgo'],float); Cx=np.array(d['Cgx'],float)
            for li in range(6):
                for h in range(8):
                    s=sharpen(A[li,h],b); sx=sharpen(X[li,h],b)
                    evs.append(s[hit].sum()); am=int(np.argmax(s)); amx=int(np.argmax(sx))
                    hit_top.append(am in hit); chance.append(len(hit)/G); last.append(s[G-1]); same.append(am==amx)
                    # WeMM correctness of what the (sharpened) read would look at: attention-weighted group cos
                    wtop.append(int(np.argmax(s@Cg)==gt)); wtop_x.append(int(np.argmax(sx@Cx)==gt)); gw.append(gates[li,h])
        evs,hit_top,chance,last,same,wtop,wtop_x,gw=map(np.array,(evs,hit_top,chance,last,same,wtop,wtop_x,gw))
        top=gw>=np.quantile(gw,0.75)
        bs='inf' if b>1e8 else str(b)
        print(f' beta={bs:>4s} ev-share {evs.mean():.3f} (uniform {chance.mean():.3f}) | argmax in ev {hit_top.mean():.3f} (chance {chance.mean():.3f}) | last-group share {last.mean():.3f} | own/other same argmax slot {same.mean():.3f} | WeMM top1 of attended mix own {wtop.mean():.3f} other {wtop_x.mean():.3f} | top-25%-gate heads: ev-share {evs[top].mean():.3f} argmax-in-ev {hit_top[top].mean():.3f} WeMM own {wtop[top].mean():.3f}')
# logit gaps (nats) at beta=1: log a_ev - log max_other
gap=[];lr=[]
for i,q in enumerate(lq):
    d=L[q]; A=d['att_own']; hit=d['hit']; G=A.shape[-1]
    for li in range(6):
        for h in range(8):
            a=A[li,h]; oth=np.delete(a,hit); gap.append(np.log(a[hit].max())-np.log(oth.max())); lr.append(np.log(a[hit].sum()*G/len(hit)))
gap=np.array(gap); lr=np.array(lr)
G=51
print('logit gap ev - max(other groups) nats: mean %.2f median %.2f p90 %.2f ; share with gap >= log(G-1)+1=%.2f: %.4f ; log(ev share/uniform) mean %.3f'%(gap.mean(),np.median(gap),np.percentile(gap,90),np.log(G-1)+1,(gap>=np.log(G-1)+1).mean(),lr.mean()))
# WeMM ranking: what a perfect pointer to the evidence group can give vs to merged group
print('LVB WeMM top1: evidence 30-s tile %d, evidence merged group %d, best-over-groups %d, other video ev group %d (of %d)'%(w30.sum(),sum(np.argmax(L[q]['cos_own_ev'])==L[q]['gt'] for q in lq),sum(np.argmax(L[q]['cos_own_all'])==L[q]['gt'] for q in lq),sum(np.argmax(L[q]['cos_oth_ev'])==L[q]['gt'] for q in lq),len(lq)))
gs=np.array([np.mean([L[q]['grpsize'][h] for h in L[q]['hit']]) for q in lq]); print('evidence group size (tiles): mean %.2f, share merged (>1 tile) %.2f'%(gs.mean(),(gs>1).mean()))
# ---- F8 dose: current checkpoint response to evidence-group content swap (ovo-112 evx = evidence groups -> other video same slot)
def p_gt(lg,gt): z=np.array(lg); z=z-z.max(); e=np.exp(z); return e[gt]/e.sum()
dp=[];ch=[];dpo=[];dm=[]
for q,d in V.items():
    l=d['lg112']; gt=d['gt']
    dp.append(p_gt(l['own_2048'],gt)-p_gt(l['evx_2048'],gt)); ch.append(int(np.argmax(l['own_2048'])!=np.argmax(l['evx_2048'])))
    dpo.append(p_gt(l['own_2048'],gt)-p_gt(l['other_2048'],gt)); dm.append(p_gt(l['evonly_m_2048'],gt)-p_gt(l['mean_2048'],gt))
dp,ch,dpo,dm=map(np.array,(dp,ch,dpo,dm))
print('VAL 209: p(correct) own - evidence-groups-swapped (lambda 1 vs 0): mean %+.4f, median %+.4f, |.|>0.01 in %d q, answer changed in %d q'%(dp.mean(),np.median(dp),(np.abs(dp)>0.01).sum(),ch.sum()))
print('VAL 209: p(correct) own - other (whole section): mean %+.4f; evonly_m - mean: mean %+.4f'%(dpo.mean(),dm.mean()))

