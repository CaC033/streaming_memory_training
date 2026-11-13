"""ovo-108: VideoMarathon multiple-choice texts with WeMM-Embedding-2B on CPU (GPU queue long). Same template as m108w.py / ovo-101:
question text = 'Find a video that contains the following visual content: ' + question, option text = same + ' ' + option. Text-only chat template,
last token <embedding>, model.embedding. CPU: bf16 weights as on GPU, DeltaNet torch fallback (fast path off, as m101w --slowpath).
Output results/r108/txt/vm_<vid>.npz (qi, gt, blind, nopt, tq, tqo). --check: time per text and compare with the GPU smoke vectors results/r108/enc_smoke/vm_253DiiFjVak.npz."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--check', type=int, default=0); ap.add_argument('--bs', type=int, default=8)
args = ap.parse_args()
import numpy as np, torch
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
for a in ('causal_conv1d_fn', 'causal_conv1d_update', 'chunk_gated_delta_rule', 'fused_recurrent_gated_delta_rule', 'FusedRMSNormGated'): setattr(mq, a, None)
mq.is_fast_path_available = False
from transformers import AutoModel, AutoProcessor
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MP = '/data/gpfs/projects/punim2888/models/WeMM-Embedding-2B'
INST_Q = 'Find a video that contains the following visual content:'
proc = AutoProcessor.from_pretrained(MP, trust_remote_code=True); proc.tokenizer.padding_side = 'right'
model = AutoModel.from_pretrained(MP, trust_remote_code=True, dtype=torch.bfloat16).eval(); EMB_ID = proc.tokenizer.convert_tokens_to_ids('<embedding>')
@torch.inference_mode()
def run(texts_):
    convs = [[{'role': 'user', 'content': [{'type': 'text', 'text': t}]}] for t in texts_]
    texts = [proc.apply_chat_template(cv, tokenize=False, add_generation_prompt=False) for cv in convs]
    out = proc(text=texts, padding=True, return_tensors='pt', truncation=True, max_length=8192)
    am = out['attention_mask']; last = out['input_ids'][torch.arange(am.shape[0]), am.sum(1) - 1]; assert bool((last == EMB_ID).all())
    return model.embedding(**out).float()
QA = {x['vid']: x for x in json.load(open(f'{B}/data/vmarathon/qa77.json'))}; QW = json.load(open(f'{B}/results/r107/qonly_train.json')); VM = sorted(QW)
def texts_of(v):
    x = QA[v]; T, nopt = [], []
    for r_ in QW[v]['recs']:
        q = x['questions'][r_['i']]; assert q['fmt'] == 'mc' and q['question'][:60] == r_['q60']; qs = q['question'].strip()
        T.append([f'{INST_Q} {qs}'] + [f'{INST_Q} {qs} {o}' for o in q['options']]); nopt.append(len(q['options']))
    return T, nopt
if args.check:
    v = '253DiiFjVak'; T, nopt = texts_of(v); z = np.load(f'{B}/results/r108/enc_smoke/vm_{v}.npz'); t0 = time.time(); E = [run(T[i]) for i in range(args.check)]; dt = time.time() - t0; nt = sum(len(T[i]) for i in range(args.check))
    cs = lambda a, b: float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))
    off = np.concatenate([[0], np.cumsum(z['nopt'])])
    d_tq = [float(np.abs(E[i][0].numpy() - z['tq'][i].astype(np.float32)).max()) for i in range(args.check)]; c_tq = [cs(E[i][0].numpy(), z['tq'][i].astype(np.float32)) for i in range(args.check)]
    d_o = [float(np.abs(E[i][1:].numpy() - z['tqo'][off[i]:off[i + 1]].astype(np.float32)).max()) for i in range(args.check)]
    print('CHECK', json.dumps(dict(n_texts=nt, sec=round(dt, 1), sec_per_text=round(dt / nt, 3), threads=torch.get_num_threads(), maxabs_q_vs_gpu=max(d_tq), min_cos_q_vs_gpu=min(c_tq), maxabs_opt_vs_gpu=max(d_o),
          total_texts=sum(len(t) for v_ in VM for t in texts_of(v_)[0]))), flush=True); sys.exit(0)
OD = f'{B}/results/r108/txt'; os.makedirs(OD, exist_ok=True); todo = [v for v in VM[args.part::args.nparts] if not os.path.exists(f'{OD}/vm_{v}.npz')]
for v in todo:
    t0 = time.time(); T, nopt = texts_of(v); flat = [t for g in T for t in g]; E = torch.cat([run(flat[i:i + args.bs]) for i in range(0, len(flat), args.bs)]); recs = QW[v]['recs']
    off = np.concatenate([[0], np.cumsum([1 + n for n in nopt])]); tq = np.stack([E[off[i]].numpy() for i in range(len(T))]); tqo = np.concatenate([E[off[i] + 1:off[i + 1]].numpy() for i in range(len(T))])
    np.savez(f'{OD}/vm_{v}.tmp.npz', qi=np.array([r_['i'] for r_ in recs]), gt=np.array([QA[v]['questions'][r_['i']]['gt'] for r_ in recs]), blind=np.array([r_['blind'] for r_ in recs]), nopt=np.array(nopt), tq=tq.astype(np.float16), tqo=tqo.astype(np.float16))
    os.replace(f'{OD}/vm_{v}.tmp.npz', f'{OD}/vm_{v}.npz'); print('TXT', v, len(T), len(flat), round(time.time() - t0, 1), flush=True)
print('ALL_DONE', flush=True)
