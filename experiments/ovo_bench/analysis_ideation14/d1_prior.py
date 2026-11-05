# zero-GPU proxy for M1 idea 4: subtract saved question-only letter logits (weight fixed at 1, not tuned) from a condition's letter logits
import sys
src=open('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation12/gate_ww/gate_whatwhen.py').read()
exec(src.split('# ---------- 0 code-level facts')[0])
def lsm(x): x=np.array(x,float); return x-np.log(np.exp(x-x.max()).sum())-x.max()
for k in ('full','sN','clip1'):
  for grp in ('D1','D2','A_right','ALL'):
    U=[]
    for d in rows:
        if grp!='ALL' and d['bk']!=grp: continue
        if 'lg_'+k not in d or 'lg_qo' not in d: continue
        a=int(np.argmax(d['lg_'+k])==d['gt']); s=lsm(d['lg_'+k])-lsm(d['lg_qo']); b=int(np.argmax(s)==d['gt'])
        U.append((d['video'],b-a))
    if not U: continue
    P('%-6s %-8s n=%4d  net %+d (+%d/-%d)  diff %s pp'%(k,grp,len(U),sum(x for _,x in U),sum(1 for _,x in U if x>0),sum(1 for _,x in U if x<0),f1(tuple(100*np.array(vboot(U,mean))))))
