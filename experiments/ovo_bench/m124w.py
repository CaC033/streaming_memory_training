"""ovo-124 reference without Qwen: WeMM-Embedding-2B text side for every sentence of results/r124/items.json. Same text-only path and template as
m111w.py run_text (the ovo-101 template used for results/r111/text): text = 'Find a video that contains the following visual content: ' + sentence,
chat template with one user turn, embedding at the final <embedding> token. -> results/r124/wemm_text.npz (E float32, n x 2048) and
wemm_text_sents.json (the sentences, same order). The analysis takes the cosine with the segments' WeMM video vectors (results/r104/tiles)."""
import os, json, time, numpy as np, torch
from transformers import AutoModel, AutoProcessor
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MP = '/data/gpfs/projects/punim2888/models/WeMM-Embedding-2B'; OD = f'{B}/results/r124'
DEV = 'cuda'; proc = AutoProcessor.from_pretrained(MP, trust_remote_code=True); proc.tokenizer.padding_side = 'right'
model = AutoModel.from_pretrained(MP, trust_remote_code=True, dtype=torch.bfloat16).to(DEV).eval(); EMB_ID = proc.tokenizer.convert_tokens_to_ids('<embedding>')
INST_Q = 'Find a video that contains the following visual content:'
def tconv(t): return [{'role': 'user', 'content': [{'type': 'text', 'text': t}]}]
@torch.inference_mode()
def run_text(texts):
    tx = [proc.apply_chat_template(tconv(t), tokenize=False, add_generation_prompt=False) for t in texts]
    out = proc(text=tx, padding=True, return_tensors='pt', truncation=True, max_length=8192)
    am = out['attention_mask']; last = out['input_ids'][torch.arange(am.shape[0]), am.sum(1) - 1]; assert bool((last == EMB_ID).all())
    return model.embedding(**{k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in out.items()}).float().cpu()
IT = json.load(open(f'{OD}/items.json'))['items']; S = sorted({it[k]['sent'] for it in IT for k in ('own', 'n1', 'n2', 'n3')}); t0 = time.time(); Eo = []
for i in range(0, len(S), 32): Eo.append(run_text([f'{INST_Q} {s}' for s in S[i:i + 32]]).numpy())
Eo = np.concatenate(Eo).astype(np.float32); np.savez(f'{OD}/wemm_text.npz', E=Eo); json.dump(S, open(f'{OD}/wemm_text_sents.json', 'w'), ensure_ascii=False)
a = run_text([f'{INST_Q} {S[0]}']).numpy()[0]; print('WEMM_TEXT', json.dumps(dict(n=len(S), dim=int(Eo.shape[1]), sec=round(time.time() - t0, 1), norm_mean=float(np.linalg.norm(Eo, axis=1).mean()), single_vs_batched_cos=float(a @ Eo[0] / (np.linalg.norm(a) * np.linalg.norm(Eo[0]))), gpu=torch.cuda.get_device_name(0), job=os.environ.get('SLURM_JOB_ID', ''), example=f'{INST_Q} {S[0]}')), flush=True)
