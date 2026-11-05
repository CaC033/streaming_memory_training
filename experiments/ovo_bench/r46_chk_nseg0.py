
import json, glob
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
new={}
for l in open(B+'/results/r46_smoke/nseg0.jsonl'):
    r=json.loads(l)
    if r.get('kind')=='q' and r['reading']=='a': new[r['id']]=r
    if r.get('kind')=='video': print({k:r[k] for k in ('chunks','sec_per_chunk','final_n_anchor_tok','final_n_vis_store','final_total','nontext_per_chunk','mem_GB')})
old={}
for f in glob.glob(B+'/results/lvb_topup/store_use_b0_M8192_p*.jsonl')+glob.glob(B+'/results/lvb_main/store_use_b0_M8192_p*.jsonl'):
    for l in open(f):
        try: r=json.loads(l)
        except: continue
        if r.get('kind')=='q' and r.get('reading')=='main' and r['id'] in new: old[r['id']]=r
same=sum(new[i]['pred']==old[i]['pred'] for i in new); md=max(max(abs(a-b) for a,b in zip(new[i]['logits'],old[i]['logits'])) for i in new)
print('questions',len(new),'matched',len(old),'same pred',same,'max abs logit diff',round(md,4), 'n_store old/new', [(old[i]['n_store'], new[i]['n_vis_store']+new[i]['n_pending']) for i in list(new)[:3]])

