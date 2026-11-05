"""Evo-3 stage 1 data: per-frame-pair mean hidden states of Breakfast videos (local subset), 1 fps 320x240, each 16 s chunk encoded alone,
at the inputs of 4 middle Gated DeltaNet layers (8, 12, 16, 20). Saves results/bf_feat.pt: per video {vid, participant, fp_sec [n], H [n, 4, 4096] fp16, labels}."""
import os, json, time, numpy as np, torch, pandas as pd
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
MODEL = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'; BF = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/breakfast'
LAY = [8, 12, 16, 20]; CH = 16
proc = AutoProcessor.from_pretrained(MODEL); model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
VTOK = model.config.video_token_id
lab = pd.concat([pd.read_parquet(f'{BF}/data/{f}') for f in sorted(os.listdir(f'{BF}/data'))])
lab = {r.video_path: r for r in lab.itertuples()}
txt = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': 'Describe the clip.'}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
out = []
for p in sorted(lab):
    fp = f'{BF}/{p}'
    if not os.path.exists(fp): continue
    t0 = time.time(); vr = VideoReader(fp, ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]; arr = vr.get_batch(idx).asnumpy(); T = len(arr)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]; chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    Hs, secs = [], []
    for c in chunks:
        meta = VideoMetadata(total_num_frames=len(c), fps=1.0, frames_indices=list(range(len(c))), duration=float(len(c)), video_backend='decord')
        inp = proc(text=[txt], videos=[np.ascontiguousarray(arr[c])], video_metadata=[meta], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
        inp = {k: (v.to('cuda') if hasattr(v, 'to') else v) for k, v in dict(inp).items()}; inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
        with torch.no_grad(): hs = model(**inp, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states
        m = inp['input_ids'][0] == VTOK; nv = int(m.sum()); nfp = len(c) // 2; per = nv // nfp
        X = torch.stack([hs[l][0][m] for l in LAY], 1)[:nfp * per].float().view(nfp, per, len(LAY), -1).mean(1)
        Hs.append(X.half().cpu()); secs += [idx[c[2 * j]] / fps + 0.5 for j in range(nfp)]
    r = lab[p]; out.append(dict(vid=r.video, path=p, participant=r.participant, camera=r.camera, fps=fps, fp_sec=np.array(secs), H=torch.cat(Hs), labels=[dict(x) for x in r.labels]))
    print(p, T, 'frames', len(secs), 'frame pairs', round(time.time() - t0, 1), 's', flush=True)
torch.save(out, 'results/bf_feat.pt'); print('ALL_DONE', len(out), flush=True)
