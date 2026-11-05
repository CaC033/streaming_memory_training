# d1_logits.py — round 14 premise checks for difficulty-1 ideas, zero GPU, saved logits + hi-res captions.
# Reuses the loader of gate_ww/gate_whatwhen.py (exec of its prefix up to section 0).
import sys
src=open('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation12/gate_ww/gate_whatwhen.py').read()
exec(src.split('# ---------- 0 code-level facts')[0])
def auroc(pos,neg):
    pos=np.array(pos);neg=np.array(neg)
    if len(pos)==0 or len(neg)==0: return np.nan
    return float(((pos[:,None]>neg[None,:]).mean()+0.5*(pos[:,None]==neg[None,:]).mean()))
def gdiff(units):  # units (video,(g,val)); stat mean(g=1)-mean(g=0)
    return vboot(units, lambda xs: mean([v for g,v in xs if g==1])-mean([v for g,v in xs if g==0]))
def gauc(units):
    return vboot(units, lambda xs: auroc([v for g,v in xs if g==1],[v for g,v in xs if g==0]))
def sm(lg): lg=np.array(lg,float); e=np.exp(lg-lg.max()); return e/e.sum()
D1=[d for d in rows if d['bk']=='D1']; D2=[d for d in rows if d['bk']=='D2']
P('D1',len(D1),'videos',len(set(d['video'] for d in D1)),'| D2',len(D2))
# comparison: stable, clip1 correct, full correct
st={i:er[i]['stable'] for i in er}
BOTH=[d for d in rows if st[d['id']]==1 and er[d['id']]['EV']==1 and corr(d,'full')==1]
P('both-correct comparison (stable, EV==1, full correct)',len(BOTH))
P('check D1 clip1 correct share',mean([corr(d,'clip1') for d in D1 if corr(d,'clip1') is not None]),'full correct share',mean([corr(d,'full') for d in D1 if corr(d,'full') is not None]))
# ---- 1 affinity: clip-only margin, D1 vs both-correct
P('\n## 1 affinity (B tree 4): clip-only margin correct - best wrong')
for k in ('clip1','clip2'):
    U=[(d['video'],(1,margin(d,k))) for d in D1 if margin(d,k) is not None]+[(d['video'],(0,margin(d,k))) for d in BOTH if margin(d,k) is not None]
    m1=[v for _,(g,v) in U if g==1]; m0=[v for _,(g,v) in U if g==0]
    P(k,'n D1',len(m1),'n both',len(m0),'median D1 %.2f both %.2f'%(np.median(m1),np.median(m0)),'| mean diff D1-both',f1(gdiff(U)),'| AUROC(both>D1) %.3f [%.3f, %.3f]'%tuple(1-np.array(gauc(U))[[0,2,1]]))
    for thr in (0.5,1.0,2.0):
        P('   share margin<%.1f: D1 %.2f both %.2f'%(thr,np.mean(np.array(m1)<thr),np.mean(np.array(m0)<thr)))
# matched-on-clip-correct (both groups clip1 correct)
U=[(d['video'],(1,margin(d,'clip1'))) for d in D1 if corr(d,'clip1')==1]+[(d['video'],(0,margin(d,'clip1'))) for d in BOTH if corr(d,'clip1')==1]
P('clip1-correct only: D1 n',sum(1 for _,(g,_) in U if g==1),'diff',f1(gdiff(U)))
# noise questions: clip1 margin of noise vs stable
NZ=[d for d in rows if st[d['id']]==0]; STB=[d for d in rows if st[d['id']]==1]
U=[(d['video'],(1,margin(d,'sN'))) for d in NZ if margin(d,'sN') is not None]+[(d['video'],(0,margin(d,'sN'))) for d in STB if margin(d,'sN') is not None]
P('noise (stable==0, n=%d) vs stable: |store A margin| mean diff'%len(NZ), f1(vboot(U,lambda xs: mean([abs(v) for g,v in xs if g==1])-mean([abs(v) for g,v in xs if g==0]))))
# ---- 2 option seen elsewhere (A seed 1) under full KV, restricted to D1
P('\n## 2 option detection history (A seed 1) on D1, full KV choice; captions restricted to before question')
for k in ('full','sN'):
  for key in ('any','outonly','out'):
    U=[]; ch=[]; 
    for d in D1:
        p=pred(d,k); Fo=d['F']
        if p is None or Fo is None or p==d['gt'] or Fo[p] is None: continue
        un=[j for j in range(len(Fo)) if j not in (p,d['gt']) and Fo[j] is not None]
        if not un: continue
        U.append((d['video'],Fo[p][key]-mean([Fo[j][key] for j in un]))); ch.append(Fo[p][key])
    P(k,key,'n',len(U),'chosen-wrong minus unchosen-wrong (pp)',f1(tuple(100*np.array(vboot(U,mean)))),'| chosen wrong seen: %d/%d'%(sum(ch),len(ch)))
# correct option: seen in span vs out of span only
co=[d['F'][d['gt']] for d in D1 if d['F'] is not None and d['F'][d['gt']] is not None]
P('D1 correct option: in-span %d, out-only %d, any %d, of %d with option words'%(sum(x['inn'] for x in co),sum(x['outonly'] for x in co),sum(x['any'] for x in co),len(co)))
# questions where premise holds: chosen wrong seen out of span AND correct seen in span
n=0;m=0
for d in D1:
    p=pred(d,'full'); Fo=d['F']
    if p is None or Fo is None or Fo[p] is None or Fo[d['gt']] is None: continue
    m+=1; n+= (Fo[p]['out']==1 and Fo[d['gt']]['inn']==1)
P('D1 full KV: chosen wrong seen outside span AND correct seen in span: %d/%d'%(n,m))
# ---- 3 answer prior (M1 idea 4)
P('\n## 3 answer prior (M1 idea 4): wrong choice == question-only choice')
for nm,pop,k in (('D1 full',D1,'full'),('D1 storeA',D1,'sN'),('D2 clip1',D2,'clip1'),('D2 clip2',D2,'clip2'),('D2 full',D2,'full')):
    U=[];B=[]
    for d in pop:
        p=pred(d,k); q=pred(d,'qo')
        if p is None or q is None or p==d['gt']: continue
        U.append((d['video'],float(p==q))); B.append((d['video'],float(q!=d['gt'])/3.0))
    est=vboot(U,mean); P(nm,'n wrong',len(U),'agree %.3f [%.3f, %.3f]'%est,'| chance (P(qo wrong)/3) %.3f'%mean([b for _,b in B]),'| count agree %d'%sum(x for _,x in U))
# ---- 4 dormant memory (B tree 8): is low confidence a danger signal at full dose?
P('\n## 4 dormant: full-KV top-option probability as a danger signal (stable & clip1-correct questions)')
POP=[d for d in rows if st[d['id']]==1 and er[d['id']]['EV']==1 and 'lg_full' in d]
U=[(d['video'],(1-corr(d,'full'),float(sm(d['lg_full']).max()))) for d in POP]
P('n',len(U),'wrong',sum(g for _,(g,_) in U),'mean pmax wrong-correct',f1(gdiff(U)),'| AUROC(conf predicts correct) %.3f [%.3f, %.3f]'%tuple(1-np.array(gauc(U))[[0,2,1]]))
pw=[v for _,(g,v) in U if g==1]; pc=[v for _,(g,v) in U if g==0]
for t in (0.5,0.7,0.9): P('   pmax>=%.1f: wrong %.2f correct %.2f'%(t,np.mean(np.array(pw)>=t),np.mean(np.array(pc)>=t)))
U=[(d['video'],(1-corr(d,'sN'),float(sm(d['lg_sN']).max()))) for d in POP if 'lg_sN' in d]
P('store A same pop: AUROC %.3f [%.3f, %.3f]'%tuple(1-np.array(gauc(U))[[0,2,1]]), 'D1 store-A pmax median %.2f'%np.median([sm(d['lg_sN']).max() for d in D1 if 'lg_sN' in d]))
P('D1 clip1 pmax median %.2f; D1 full pmax median %.2f'%(np.median([sm(d['lg_clip1']).max() for d in D1 if 'lg_clip1' in d]),np.median([sm(d['lg_full']).max() for d in D1 if 'lg_full' in d])))
