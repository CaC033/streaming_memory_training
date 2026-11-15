"""ovo-125 precompute (teacher side): WeMM-Embedding-2B text-side embedding of every sentence of results/r125/sents.json. Same text-only path and
template as ovo-124's m124w.py (= m111w.py run_text, the ovo-101 template): text = 'Find a video that contains the following visual content: ' +
sentence. --part p --nparts n encodes sentences p::n -> results/r125/wemm_text_part<p>of<n>.npy (float32, unit-normalised in the analysis)."""
import os, json, time, argparse, numpy as np, torch
from transformers import AutoModel, AutoProcessor
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); A = ap.parse_args()
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MP = '/data/gpfs/projects/punim2888/models/WeMM-Embedding-2B'; OD = f'{B}/results/r125'; fo = f'{OD}/wemm_text_part{A.part}of{A.nparts}.npy'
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
S = [x['s'] for x in json.load(open(f'{OD}/sents.json'))][A.part::A.nparts]; t0 = time.time(); Eo = []
if not os.path.exists(fo):
    for i in range(0, len(S), 64):
        Eo.append(run_text([f'{INST_Q} {s}' for s in S[i:i + 64]]).numpy())
        if (i // 64) % 50 == 0: print('W', A.part, i, len(S), round(time.time() - t0, 1), flush=True)
    Eo = np.concatenate(Eo).astype(np.float32); np.save(fo + '.tmp.npy', Eo); os.replace(fo + '.tmp.npy', fo)
    a = run_text([f'{INST_Q} {S[0]}']).numpy()[0]; print('WEMM_TEXT', json.dumps(dict(part=A.part, nparts=A.nparts, n=len(S), dim=int(Eo.shape[1]), sec=round(time.time() - t0, 1), single_vs_batched_cos=float(a @ Eo[0] / (np.linalg.norm(a) * np.linalg.norm(Eo[0]))), gpu=torch.cuda.get_device_name(0), job=os.environ.get('SLURM_JOB_ID', ''), example=f'{INST_Q} {S[0]}')), flush=True)
print('ALL_DONE125W', flush=True)
