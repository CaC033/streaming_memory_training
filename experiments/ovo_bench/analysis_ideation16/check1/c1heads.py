import numpy as np,glob,json
D='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r44'
ids=[];A=[];C0=None
for f in sorted(glob.glob(D+'/npz/*.npz')):
    z=np.load(f); amc=list(z['amcond'])
    if C0 is None: C0=amc
    assert amc==C0
    ids.append(int(f.split('/')[-1][:-4])); A.append(z['am'][:,3:6].astype(np.float16))   # layers 15,19,23; all heads; 5 segs
np.savez_compressed('c1_heads.npz',ids=np.array(ids),am=np.stack(A),conds=np.array(C0))
print(len(ids),np.stack(A).shape,C0)
