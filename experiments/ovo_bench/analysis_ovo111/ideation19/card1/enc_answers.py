
import os, json, time, numpy as np, torch
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','8')))
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
for a in ('causal_conv1d_fn','causal_conv1d_update','chunk_gated_delta_rule','fused_recurrent_gated_delta_rule','FusedRMSNormGated'): setattr(mq,a,None)
mq.is_fast_path_available=False
from transformers import AutoModel, AutoProcessor
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=B+'/analysis_ovo111/ideation19/card1'
MP='/data/gpfs/projects/punim2888/models/WeMM-Embedding-2B'; INST_Q='Find a video that contains the following visual content:'
QF={x['id']:x for x in json.load(open(B+'/data/vmt/qa_final.json'))}
ids=[]
for f in ('streams_train_askall.json','streams_train_extra.json'):
    for s in json.load(open(B+'/data/vmt/'+f)):
        for q in s['qs']:
            if q['id'] not in ids and QF[q['id']]['fmt']=='mc': ids.append(q['id'])
texts=[QF[i]['options'][QF[i]['gt']].strip() for i in ids]
print('unique train mc questions',len(ids),flush=True)
proc=AutoProcessor.from_pretrained(MP,trust_remote_code=True); proc.tokenizer.padding_side='right'
model=AutoModel.from_pretrained(MP,trust_remote_code=True,dtype=torch.bfloat16).eval(); EMB_ID=proc.tokenizer.convert_tokens_to_ids('<embedding>')
@torch.inference_mode()
def run(ts):
    convs=[[{'role':'user','content':[{'type':'text','text':t}]}] for t in ts]
    tt=[proc.apply_chat_template(cv,tokenize=False,add_generation_prompt=False) for cv in convs]
    out=proc(text=tt,padding=True,return_tensors='pt',truncation=True,max_length=512)
    am=out['attention_mask']; last=out['input_ids'][torch.arange(am.shape[0]),am.sum(1)-1]; assert bool((last==EMB_ID).all())
    return model.embedding(**out).float().numpy()
t0=time.time(); E=[]
for i in range(0,len(texts),32):
    E.append(run([f'{INST_Q} {t}' for t in texts[i:i+32]]))
    if i%640==0: print('enc',i,round(time.time()-t0,1),flush=True)
E=np.concatenate(E); np.savez(OD+'/ans_vec.npz',ids=np.array(ids),E=E.astype(np.float16)); print('saved',E.shape,round(time.time()-t0,1),flush=True)

