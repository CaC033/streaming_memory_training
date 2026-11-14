
import pickle, numpy as np, json
OD='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/checker2'
F=pickle.load(open(OD+'/feat.pkl','rb')); V=F['val']; L=F['lvb']; gates=np.abs(F['gates'])
print('gates |g| per layer max/mean',gates.max(1).round(3).tolist(),gates.mean(1).round(3).tolist())
lq=list(L)
w30=np.array([int(np.argmax(L[q]['cos_own30'])==L[q]['gt']) for q in lq])
# logit gaps (nats) at beta=1: log a_ev - log max_other
gap=[];lr=[]
for i,q in enumerate(lq):
    d=L[q]; A=d['att_own']; hit=d['hit']; G=A.shape[-1]
    for li in range(6):
        for h in range(8):
            a=A[li,h]; oth=np.delete(a,hit)
            if len(oth)==0: continue
            gap.append(np.log(a[hit].max())-np.log(oth.max())); lr.append(np.log(a[hit].sum()*G/len(hit)))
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

