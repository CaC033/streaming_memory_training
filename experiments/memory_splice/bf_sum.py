"""Breakfast: can the model's own summary-token states segment video by action (semantics), where mean visual states only separate scenes?
Each chunk is encoded alone (1 fps, 320x240). Per chunk we keep, at several layers: mean of visual-token states; state of the last summary-prompt
token and mean over summary-prompt tokens; and (reference only, action-specific prompt) the answer-position state after 'What is the person doing?'."""
import os, json, glob, numpy as np, torch, torch.nn.functional as F, pandas as pd
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
torch.manual_seed(0); DEV = 'cuda'
M = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
BF = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/breakfast'
OUT = 'results/bf_sum'; os.makedirs(OUT, exist_ok=True)
proc = AutoProcessor.from_pretrained(M)
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
VTOK = model.config.video_token_id; LAYERS = [8, 16, 24, 32]; CHUNKS = [16, 8, 4]
SUMP = 'In summary, this part of the video shows'; QP = 'What is the person doing?'
t_sum = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': SUMP}]}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
t_q = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': QP}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
IMEND = proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
ann = pd.concat([pd.read_parquet(f) for f in glob.glob(BF + '/data/*.parquet')]); ann = ann[ann.camera == 'cam01'].drop_duplicates('video_path')
LAB = {os.path.basename(r['video_path']).replace('.avi', ''): list(r['labels']) for _, r in ann.iterrows()}
D = {C: dict(vid=[], seg=[], cov=[], **{f'{f}_L{L}': [] for f in ['visual mean', 'summary last', 'summary mean', 'question answer position'] for L in LAYERS}) for C in CHUNKS}
first = True
for p in sorted(glob.glob(f'{BF}/videos/*/cam01/*.avi')):
    v = os.path.basename(p).replace('.avi', ''); vr = VideoReader(p, ctx=cpu(0)); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = torch.from_numpy(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2).float()
    arr = F.interpolate(arr, size=(240, 320), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy(); T = len(arr)
    for C in CHUNKS:
        for k, c0 in enumerate(range(0, T, C)):
            c = list(range(c0, min(c0 + C, T))); c = c[:len(c) - len(c) % 2]
            if len(c) < max(2, C // 2): continue
            mv = VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord')
            outs = {}
            for nm, tx in [('s', t_sum), ('q', t_q)]:
                inp = proc(text=[tx], videos=[np.ascontiguousarray(arr[c])], video_metadata=[mv], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to(DEV)
                with torch.no_grad(): o = model.model(**inp, output_hidden_states=True, use_cache=False)
                ids = inp['input_ids'][0]; vm = ids == VTOK; lastv = int(vm.nonzero().max())
                if nm == 's':
                    e = lastv + 1 + int((ids[lastv + 1:] == IMEND).nonzero().min()); sp = torch.arange(lastv + 2, e, device=DEV)   # skip vision_end
                    if first: print('summary tokens:', repr(proc.tokenizer.decode(ids[sp])), flush=True); first = False
                for L in LAYERS:
                    h = o.hidden_states[L][0].float()
                    if nm == 's':
                        outs[f'visual mean_L{L}'] = h[vm].mean(0); outs[f'summary last_L{L}'] = h[sp[-1]]; outs[f'summary mean_L{L}'] = h[sp].mean(0)
                    else: outs[f'question answer position_L{L}'] = h[-1]
            for kk, x in outs.items(): D[C][kk].append(x.half().cpu().numpy())
            t0s, t1s = c[0] * fps, (c[-1] + 1) * fps; cov = {}     # labels are in original frame units (same as bf_err2.py)
            for a in LAB.get(v, []):
                ov = max(0, min(a['end'], t1s) - max(a['start'], t0s))
                if ov > 0: cov[a['label']] = cov.get(a['label'], 0) + ov
            D[C]['vid'].append(v); D[C]['seg'].append(k); D[C]['cov'].append(cov)
    print(v, T, {C: len(D[C]['vid']) for C in CHUNKS}, flush=True)
for C in CHUNKS:
    np.savez(f'{OUT}/feats_c{C}.npz', vid=np.array(D[C]['vid']), seg=np.array(D[C]['seg']), cov=np.array([json.dumps(x) for x in D[C]['cov']]),
             **{k.replace(' ', '_'): np.stack(D[C][k]) for k in D[C] if '_L' in k})
print('ALL_DONE', flush=True)
