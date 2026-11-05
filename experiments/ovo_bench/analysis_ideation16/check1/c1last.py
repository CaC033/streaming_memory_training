import numpy as np,glob
D='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r44'
ids=[];A=[];C0=None
for f in sorted(glob.glob(D+'/npz/*.npz')):
    z=np.load(f); amc=list(z['amcond'])
    if C0 is None: C0=amc
    assert amc==C0
    ids.append(int(f.split('/')[-1][:-4])); A.append(z['al'].astype(np.float16))   # all 8 layers; all heads; 5 segs; last token
np.savez_compressed('c1_heads_last.npz',ids=np.array(ids),al=np.stack(A),conds=np.array(C0))
print(len(ids),np.stack(A).shape)
