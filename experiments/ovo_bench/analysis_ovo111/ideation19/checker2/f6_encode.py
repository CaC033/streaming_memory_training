
"""checker2 F6: closed-form word-anchored map WeMM-text -> Qwen3.5-2B input embeddings; does WeMM segment content survive the map?"""
import os, sys, json, re, time, collections, numpy as np, torch
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','8')))
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
for a in ('causal_conv1d_fn','causal_conv1d_update','chunk_gated_delta_rule','fused_recurrent_gated_delta_rule','FusedRMSNormGated'): setattr(mq,a,None)
mq.is_fast_path_available=False
from transformers import AutoModel, AutoProcessor, AutoTokenizer
from safetensors import safe_open
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD=B+'/analysis_ovo111/ideation19/checker2'
MP='/data/gpfs/projects/punim2888/models/WeMM-Embedding-2B'; QP='/data/gpfs/projects/punim2888/models/Qwen3.5-2B'
INST_Q='Find a video that contains the following visual content:'
STOP=set("""a an the of to in on at for with by from and or but is are was were be been being this that these those it its his her their them they he she we you i
 as into onto over under than then there here what which who whom whose when where why how not no yes do does did done has have had having can could would should will may might must
 very more most some any each both all one two three four five six seven eight nine ten first second third other another such only also just about after before while during
 up down out off again further once same own so too s t don now video shown shows show seen appears appear person people man woman someone something""".split())
def words(s): return [w for w in re.findall(r"[a-z][a-z'-]+", s.lower()) if len(w)>=3 and w not in STOP]
QF=json.load(open(B+'/data/vmt/qa_final.json'))
LQ={x['id']:x for x in map(json.loads,open(B+'/data/lvb_full_stream.jsonl'))}
VALL=json.load(open(B+'/data/qsel51.json'))['videos']
TL=B+'/results/r101/r83v/v'
lvb_qs=[]
for v in VALL:
    z=np.load(f'{TL}/{v}.npz')
    for qid in z['qids']:
        lvb_qs.append((v,int(qid)))
evw=set(); 
for v,qid in lvb_qs:
    for o in LQ[qid]['options']: evw.update(words(o))
cnt=collections.Counter(w for x in QF for o in x['options'] for w in words(o))
fitw=[w for w,_ in cnt.most_common() if w not in evw][:3000]
evw=sorted(evw)
print('fit words',len(fitw),'eval words',len(evw),flush=True)
ALLW=fitw+evw
# Qwen side
tok=AutoTokenizer.from_pretrained(QP)
idx=json.load(open(QP+'/model.safetensors.index.json'))['weight_map']
ek=[k for k in idx if k.endswith('embed_tokens.weight')]; print('embed keys',ek,flush=True)
with safe_open(QP+'/'+idx[ek[0]],'pt') as f: EMB=f.get_tensor(ek[0]).float()
print('EMB',tuple(EMB.shape),flush=True)
def qemb(w):
    ids=tok(' '+w,add_special_tokens=False)['input_ids']; return EMB[ids].mean(0).numpy(), len(ids)
QE=np.stack([qemb(w)[0] for w in ALLW]); NT=np.array([qemb(w)[1] for w in ALLW])
# WeMM side
proc=AutoProcessor.from_pretrained(MP,trust_remote_code=True); proc.tokenizer.padding_side='right'
model=AutoModel.from_pretrained(MP,trust_remote_code=True,dtype=torch.bfloat16).eval(); EMB_ID=proc.tokenizer.convert_tokens_to_ids('<embedding>')
@torch.inference_mode()
def run(texts_):
    convs=[[{'role':'user','content':[{'type':'text','text':t}]}] for t in texts_]
    texts=[proc.apply_chat_template(cv,tokenize=False,add_generation_prompt=False) for cv in convs]
    out=proc(text=texts,padding=True,return_tensors='pt',truncation=True,max_length=512)
    am=out['attention_mask']; last=out['input_ids'][torch.arange(am.shape[0]),am.sum(1)-1]; assert bool((last==EMB_ID).all())
    return model.embedding(**out).float().numpy()
t0=time.time(); WE=[]
for i in range(0,len(ALLW),32):
    WE.append(run([f'{INST_Q} {w}' for w in ALLW[i:i+32]]))
    if i%640==0: print('enc',i,round(time.time()-t0,1),flush=True)
WE=np.concatenate(WE)
np.savez(OD+'/f6_words.npz',words=np.array(ALLW),nfit=len(fitw),WE=WE.astype(np.float16),QE=QE.astype(np.float16),NT=NT)
print('saved',WE.shape,QE.shape,round(time.time()-t0,1),flush=True)

