
import json,glob,collections,os
E="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments"; OB=E+"/ovo_bench"
def peek(pat,n=1):
    fs=sorted(glob.glob(pat)); print("##",pat,len(fs))
    if not fs: return
    conds=collections.Counter(); first=None
    for f in fs[:3]:
        for line in open(f,errors='ignore'):
            try: d=json.loads(line)
            except: continue
            if first is None: first=d
            conds[(d.get('cond'),d.get('variant'),d.get('mode'))]+=1
    print({k:(str(v)[:80]) for k,v in first.items()}); print(conds.most_common(30))
peek(E+"/memory_splice/results/lvb_evonly/p*.jsonl")
peek(OB+"/results/lvb_main/*.jsonl"); peek(OB+"/results/lvb_abl/*.jsonl")
peek(OB+"/results/r28/answer_p0.jsonl"); peek(OB+"/results/lvb_stateswap/stateswap_store_use_M8192_p0.jsonl")
peek(E+"/memory_splice/results/lvb_boost/*.jsonl"); peek(E+"/memory_splice/results/lvb_fact/*.jsonl")
w=json.load(open(OB+"/analysis_ideation12/gate_ww/ww_rows.json")); print("ww",len(w),list(w[0].keys()))
print(os.listdir(OB+"/results/r28")); print(open(OB+"/results/r28/analysis.txt").read()[:1500])
