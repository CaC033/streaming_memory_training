
import json,glob,numpy as np,os
OB="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench"
f=sorted(glob.glob(OB+"/results/r31/feat/*.npz"))[0]; z=np.load(f,allow_pickle=True); print(f, {k:(z[k].shape,z[k].dtype) for k in z.files})
for p in [OB+"/results/r28/answer_p0.jsonl", OB+"/results/lvb_stateswap/stateswap_store_use_M8192_p0.jsonl"]:
    import collections; C=collections.Counter(); first=None
    for l in open(p):
        x=json.loads(l)
        if 'logits' not in x: continue
        if first is None: first=x
        C[tuple((k,str(x.get(k))) for k in ('cond','reading','state','snap','variant') if k in x)]+=1
    print(p); print({k:str(v)[:60] for k,v in first.items()}); print(C.most_common(20))
print(open(OB+"/results/r28/analysis.txt").read()[:2500])
print(os.listdir(OB+"/results/lvb_stateswap/donor_stateswap_store_use_M8192_p0.jsonl")[:5])
