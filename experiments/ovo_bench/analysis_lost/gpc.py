
import json,glob
OB="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/"
g={}
for f in glob.glob(OB+'lvb_main/store_use_b0_M8192_p*.jsonl')+glob.glob(OB+'lvb_topup/store_use_b0_M8192_p*.jsonl'):
    for l in open(f):
        x=json.loads(l)
        if x.get('kind')=='video': g[x['video']]=(x['groups_per_chunk_mean'],x['groups_per_chunk_min'],x['chunks'])
print(json.dumps(g))

