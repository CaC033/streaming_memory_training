#!/usr/bin/env python
"""Zero-GPU re-scoring of saved per-question letter scores with a letter-position-preference correction.
Scorings:
  raw : argmax of the 4 letter scores in the original option order == gt (what ovo-68..116 reported)
  m1  : leave-one-video-out position-mean correction. Per condition: centre each question's 4 scores (subtract their mean);
        for the questions of video v, subtract the mean centred score of each option position computed on the OTHER videos
        of the same condition; argmax == gt. Uses no answer labels.
  m2  : same, but the position mean is the average over the 4 gt classes of the class-conditional means on the other videos
        (removes the part of the position mean that is due to an unbalanced answer key). Uses labels of other videos only.
  avg : real 4-cyclic-order average where the 4 orders were run (as an123.py): each original option's score summed over orders
        (a 4-forward-pass ensemble).
  s4  : mean over the 4 cyclic orders of the single-order right count (expected single-pass accuracy; no ensembling).
  m1s4: m1 applied inside each of the 4 orders, then the mean of the 4 right counts.
Intervals: 95% bootstrap over videos, 5,000 multinomial resamples, seed 20261115 (sum of per-video counts, as an123.py).
"""
import json, glob, os, sys, csv, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; RS=B+'/results/'
OUT=os.path.dirname(os.path.abspath(__file__))
# name -> (glob, model, ref condition, extra pairs)
SETS=[
 ('r66/v','9B full LVBench','S1',[]),
 ('r70/v','9B full LVBench','S1',[('B1','B0'),('B2','B1')]),
 ('r68/v','9B','C0',[]),
 ('r71/v','9B','C0',[('P1','Q0'),('P2','Q0'),('P1','P2')]),
 ('r75/v','9B','H8192',[('HPc2048','H2048'),('HPc1024','H1024'),('HPd2048','H2048'),('HPd1024','H1024'),('HPs2048','H2048'),('HPs1024','H1024'),('U2048','H2048'),('U1024','H1024'),('P2048','H2048'),('P1024','H1024')]),
 ('r79/v','9B','B8192',[(f'{a}{m}',f'{b}{m}') for m in (8192,2048,1024) for a,b in (('own','B'),('ctrl','B'),('own','ctrl'))]),
 ('r82/v','9B','w9',[('unl','w600'),('unl','w30')]),
 ('r84/v','9B','C0',[]),
 ('r85/lvb/v','9B','C0',[(f'{p}_{a}',f'{p}_{b}') for p in ('distill','full','noce') for a,b in (('ev','ctrl'),('evonly','qonly'),('own2','oth'))]+[('C0','qonly')]),
 ('r86/v','9B','c0',[]),
 ('r88/v','9B','base',[]),
 ('r89/v','9B','base',[('1024_all','1024_none'),('1024_other','1024_none'),('1024_all','1024_other'),('512_all','512_none'),('256_all','256_none')]),
 ('r90/lvb_m1/v','9B','none',[]),('r90/lvb_m8/v','9B','none',[]),
 ('r91/lvb/v','9B','A_none',[('B_iso_trained_own','B_none'),('B_iso_untrained_own','B_none')]),
 ('r93/v','9B','none',[]),
 ('r95/v','9B','T_all_b0',[]),
 ('r96/v','9B','qonly_streampos',[]),
 ('r97/lvb','9B','qonly',[]),
 ('r98/v','9B','none',[]),
 ('r99/lvb314','9B','none',[]),
 ('r100/s1lvb','2B','b1',[('full','perhead'),('b1','qonly'),('full','qonly'),('perhead','qonly')]),
 ('r102/s1lvb','0.8B','b1',[('full','perhead'),('b1','qonly'),('full','qonly')]),
 ('r103/e3/Qwen3.5-2B','2B','b1',[('early','full')]),
 ('r103/e3/Qwen3.5-0.8B','0.8B','b1',[('early','full')]),
 ('r101/ab','2B','qonly_text',[('ev1','uni1024'),('ev2','ev1')]),
 ('r104/lvb_warm','2B','carved_none',[('carved_none','base'),('carved_none','qonly'),('masked_none','qonly'),('own','base')]),
 ('r106/lvb','2B','carved_none',[('carved_none','base'),('carved_none','qonly'),('masked_none','qonly'),('own','base')]),
 ('r107/lvb','2B','carved_none',[('carved_none','base'),('carved_none','qonly'),('masked_none','qonly'),('own','base')]),
 ('r111/lvb','2B','carved_none',[('carved_none','base'),('carved_none','qonly'),('masked_none','qonly'),('own','base')]),
 ('r113/lvb','2B','carved_none',[('own','mean'),('own_chk','own')]),
 ('r116/lvb','2B','carved_none',[('A:own','A:mean'),('B:own','B:mean'),('carved_none','qonly')]),
 ('r123/lvb','2B','r0',[]),('r123/lvb_b','2B','r0',[]),
]
for f in sorted(glob.glob(RS+'r117/*_lvb_part0.jsonl'))+sorted(glob.glob(RS+'r118/eval/*_lvb.jsonl'))+sorted(glob.glob(RS+'r119/eval/*_lvb.jsonl'))+sorted(glob.glob(RS+'r120/eval/*.jsonl'))+sorted(glob.glob(RS+'r122/eval/*_lvb.jsonl')):
    SETS.append((f.replace(RS,''),'2B','none' if '/r120/' not in f else 'q',[]))
for nm in ('D','Dft','L'): SETS.append((f'r121/eval/{nm}_lvb_part*.jsonl','2B','none',[]))

def load(name):
    p=RS+name
    fs=sorted(glob.glob(p+'/*.jsonl')) if os.path.isdir(p) else sorted(glob.glob(p))
    rows=[];skip=0
    for f in fs:
        for l in open(f):
            r=json.loads(l)
            if r.get('kind')!='q': continue
            lg=r['lg'] if 'lg' in r else {k:v['lg'] for k,v in r['R'].items()}
            if any(len(v)!=4 for v in lg.values()): skip+=1; continue
            rows.append({'id':r['id'],'video':r['video'],'gt':int(r['gt']),'task':r.get('task',''),'lg':lg})
    rows.sort(key=lambda r:(r['video'],r['id']))
    return rows,skip

def prep(rows):
    vids=sorted({r['video'] for r in rows}); cl=np.array([vids.index(r['video']) for r in rows]); gt=np.array([r['gt'] for r in rows])
    return vids,cl,gt
def mat(rows,key):
    return np.array([r['lg'][key] for r in rows],float)
def right_raw(X,gt): return (X.argmax(1)==gt).astype(float)
def lovo_bias(X,cl,nv,gt=None):
    Xc=X-X.mean(1,keepdims=True)
    if gt is None:
        S=np.zeros((nv,4)); np.add.at(S,cl,Xc); n=np.bincount(cl,minlength=nv).astype(float)
        b=(S.sum(0)[None]-S)/(n.sum()-n)[:,None]
    else:
        b=np.zeros((nv,4)); k=0
        for g in range(4):
            m=gt==g
            if m.sum()==0: continue
            S=np.zeros((nv,4)); np.add.at(S,cl[m],Xc[m]); n=np.bincount(cl[m],minlength=nv).astype(float)
            d=(n.sum()-n); d[d==0]=np.nan
            b+=np.nan_to_num((S.sum(0)[None]-S)/d[:,None]); k+=1
        b/=k
    return Xc,b
def right_m(X,cl,nv,gt,balanced):
    Xc,b=lovo_bias(X,cl,nv,gt if balanced else None)
    return ((Xc-b[cl]).argmax(1)==gt).astype(float), b
def right_avg(rows,base,gt):
    S=np.zeros((len(rows),4))
    for k in range(4):
        X=mat(rows,f'{base}@o{k}'); S+=X[:,[(j-k)%4 for j in range(4)]]
    return (S.argmax(1)==gt).astype(float)

rng=np.random.default_rng(20261115)
WCACHE={}
def ci(v,cl,nv):
    if nv not in WCACHE: WCACHE[nv]=np.random.default_rng(20261115).multinomial(nv,[1/nv]*nv,size=5000)
    b=WCACHE[nv]@np.bincount(cl,weights=v,minlength=nv); lo,hi=np.percentile(b,[2.5,97.5]); return float(v.sum()),float(lo),float(hi)

condrows=[];pairrows=[];biasrows=[];setinfo=[]
for name,model,ref,extra in SETS:
    rows,skip=load(name)
    if not rows: print('EMPTY',name); continue
    vids,cl,gt=prep(rows); nv=len(vids)
    keys=list(rows[0]['lg'].keys())
    keys=[k for k in keys if all(k in r['lg'] for r in rows)]
    has_o={k.split('@')[0] for k in keys if k.endswith('@o0')}
    full4={b for b in has_o if all(f'{b}@o{j}' in keys for j in range(4))}
    bases=[k for k in keys if '@' not in k]+sorted(has_o,key=lambda b: keys.index(b+'@o0'))
    setinfo.append((name,model,len(rows),nv,skip,len(bases),len(full4)))
    R={}
    for b in bases:
        X=mat(rows,b if b in keys else b+'@o0')
        raw=right_raw(X,gt); m1,b1=right_m(X,cl,nv,gt,False); m2,b2=right_m(X,cl,nv,gt,True)
        av=right_avg(rows,b,gt) if b in full4 else None
        s4=m1s4=None; s4list=[]; m1list=[]
        if b in full4:
            s4=np.zeros(len(rows)); m1s4=np.zeros(len(rows))
            for k in range(4):
                Xk=mat(rows,f'{b}@o{k}'); gk=(gt-k)%4
                a_=right_raw(Xk,gk); b_,_=right_m(Xk,cl,nv,gk,False); s4+=a_/4; m1s4+=b_/4; s4list.append(int(a_.sum())); m1list.append(int(b_.sum()))
        R[b]={'raw':raw,'m1':m1,'m2':m2,'avg':av,'s4':s4,'m1s4':m1s4}
        Xc=X-X.mean(1,keepdims=True); pred=np.bincount(X.argmax(1),minlength=4)
        condrows.append([name,model,b,len(rows),int(raw.sum()),int(m1.sum()),int(m2.sum()),'' if av is None else int(av.sum()),
                         '' if av is None else int((m1==av).sum()), '' if av is None else int((raw==av).sum()),
                         '' if s4 is None else round(float(s4.sum()),2), '' if s4 is None else '/'.join(map(str,s4list)), '' if s4 is None else round(float(m1s4.sum()),2), '' if s4 is None else '/'.join(map(str,m1list))])
        biasrows.append([name,model,b]+[round(float(x),3) for x in Xc.mean(0)]+list(map(int,pred))+list(map(int,np.bincount(gt,minlength=4))))
    pairs=[(b,ref) for b in bases if b!=ref and ref in R]
    for b in bases:
        for s,t in (('own','other'),('own','oth'),('_own','_oth'),('own2','oth')):
            if s in b:
                o=b.replace(s,t)
                if o in R and o!=b and (b,o) not in pairs: pairs.append((b,o))
        if 'masked' in b and 'none' not in b and 'masked_none' in R and (b,'masked_none') not in pairs: pairs.append((b,'masked_none'))
    for a,b in extra:
        if a in R and b in R and (a,b) not in pairs: pairs.append((a,b))
    for a,b in pairs:
        row=[name,model,a,b]
        for mode in ('raw','m1','m2','avg','s4','m1s4'):
            if R[a][mode] is None or R[b][mode] is None: row+=['','','']; continue
            d,lo,hi=ci(R[a][mode]-R[b][mode],cl,nv); row+=[round(d,2),round(lo,1),round(hi,1)]
        pairrows.append(row)
with open(OUT+'/rescore_conditions.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['set','model','condition','n','right_raw_o0','right_m1_lovo_posmean','right_m2_lovo_gtbalanced','right_4order_avg','n_same_m1_vs_avg','n_same_raw_vs_avg','right_single_order_mean4','right_each_order_o0_o3','right_m1_single_order_mean4','right_m1_each_order']); w.writerows(condrows)
with open(OUT+'/rescore_pairs.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['set','model','a','b']+[f'{m}_{s}' for m in ('raw','m1','m2','avg','s4','m1s4') for s in ('diff','lo','hi')]); w.writerows(pairrows)
with open(OUT+'/rescore_position_bias.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['set','model','condition','mean_centred_score_A','B','C','D','pred_A','pred_B','pred_C','pred_D','gt_A','gt_B','gt_C','gt_D']); w.writerows(biasrows)
with open(OUT+'/rescore_sets.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['set','model','n_q','n_videos','skipped_non4opt','n_conditions','n_conditions_with_4_orders']); w.writerows(setinfo)
print('sets',len(setinfo),'conds',len(condrows),'pairs',len(pairrows))
for s in setinfo: print(s)

