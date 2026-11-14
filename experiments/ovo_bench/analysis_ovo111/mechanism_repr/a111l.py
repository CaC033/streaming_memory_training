
import json, glob, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
def cen(x): x=np.asarray(x,float); return x-x.mean()
for tag,d in (('ovo-111','r111/lvb'),('ovo-107','r107/lvb')):
    R=[json.loads(l) for f in sorted(glob.glob(f'{B}/results/{d}/*.jsonl')) for l in open(f)]; R=[r for r in R if r.get('kind')=='q']
    vids=sorted(set(r['video'] for r in R)); acc={'none':0,'own':0,'none+bias':0,'own-bias':0,'other':0}
    for v in vids:
        tr=[r for r in R if r['video']!=v and len(r['lg']['own'])==4]; mu=np.mean([cen(np.array(r['lg']['own'])-np.array(r['lg']['carved_none'])) for r in tr],0)
        for r in R:
            if r['video']!=v: continue
            n=np.array(r['lg']['carved_none'],float); o=np.array(r['lg']['own'],float); b=mu if len(n)==4 else 0
            acc['none']+=np.argmax(n)==r['gt']; acc['own']+=np.argmax(o)==r['gt']; acc['other']+=np.argmax(r['lg']['other'])==r['gt']; acc['none+bias']+=np.argmax(n+b)==r['gt']; acc['own-bias']+=np.argmax(o-b)==r['gt']
    print(tag,len(R),{k:int(x) for k,x in acc.items()})

