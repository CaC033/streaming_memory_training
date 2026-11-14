
import json, glob, numpy as np, time, os
t0=time.time()
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=B+'/analysis_ovo111/ideation19/checker1'
QF={x['id']:x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
VS=json.load(open(f'{B}/data/vmt/streams_val2.json')); valstems=set(pc['stem'] for s in VS for pc in s['pieces'])
txt=[];vec=[]; seen=set(); nf=0
for f in sorted(glob.glob(f'{B}/results/r111/text/*.npz')):
    stem=os.path.basename(f)[:-4]
    if stem in valstems: continue
    z=np.load(f); off=np.concatenate([[0],np.cumsum(z['nopt'])]); nf+=1
    for j,i in enumerate(z['ids']):
        x=QF.get(str(i)) or QF.get(i)
        if x is None: continue
        for k,o in enumerate(x['options']):
            key=o.strip().lower()
            if key in seen or k>=off[j+1]-off[j]: continue
            seen.add(key); txt.append(o.strip()); vec.append(z['tqo'][off[j]+k])
V=np.stack(vec).astype(np.float16)
np.savez(OD+'/lib.npz',V=V,txt=np.array(txt))
print('files',nf,'excluded val stems',len(valstems),'phrases',len(txt),'time',round(time.time()-t0,1)); print(txt[:15])

