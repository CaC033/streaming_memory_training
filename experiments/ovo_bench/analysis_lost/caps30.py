
import json
CP="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/lvb_cap_hr/"
req=json.load(open("/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_lost/sample30_req.json"))
out={}
for i,r in req.items():
    d=json.load(open(CP+r['video']+'.json'))
    sel=[j for j,(a,b) in enumerate(d['chunk_times']) if b>r['a'] and a<=r['b']]
    if len(sel)>3: sel=sel[:2]+sel[-1:]
    out[i]=[[d['chunk_times'][j],d['captions'][j][:700]] for j in sel]
json.dump(out,open("/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_lost/sample30_caps.json","w"))
print(sum(len(v) for v in out.values()))

