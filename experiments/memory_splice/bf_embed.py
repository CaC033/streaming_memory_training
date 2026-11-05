
import os, json, argparse, numpy as np, torch, torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--chunk', type=int, default=16); ap.add_argument('--out', default='results/segemb_bf')
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
M = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'; VD = 'data/nextqa/NExTVideo'
proc = AutoProcessor.from_pretrained(M)
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
VTOK = model.config.video_token_id; LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 32]
import pandas as pd, glob
BF = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/breakfast'
ann = pd.concat([pd.read_parquet(f) for f in glob.glob(BF + '/data/*.parquet')])
ann = ann[ann.camera == 'cam01'].drop_duplicates('video_path')
paths = sorted(glob.glob(BF + '/videos/*/cam01/*.avi'))
LAB = {}
for _, row in ann.iterrows():
    key = row['participant'] + '_' + row['video'].split('_')[-1] if '_' in row['video'] else row['video']
    LAB[os.path.basename(row['video_path']).replace('.avi', '')] = list(row['labels'])
meta = {os.path.basename(p).replace('.avi', ''): p for p in paths}; vids = sorted(meta)
print('videos', len(vids), 'with labels', sum(v in LAB for v in vids), 'example ann key', list(LAB)[:3], flush=True)
vids = [v for i, v in enumerate(vids) if i % args.nparts == args.part]
out = f'{args.out}/c{args.chunk}_part{args.part}.npz'
if os.path.exists(out): print('exists'); raise SystemExit
E, V, K, SPL = [], [], [], []
tmpl = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}]}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
for vi, v in enumerate(vids):
    vr = VideoReader(meta[v], ctx=cpu(0)); fps = vr.get_avg_fps(); n = len(vr); dur = n / fps
    secs = np.arange(0.5, dur, 1.0); idx = [min(n - 1, int(round(x * fps))) for x in secs]
    arr = torch.from_numpy(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2).float()
    arr = F.interpolate(arr, size=(240, 320), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
    T = len(arr)
    for k, c0 in enumerate(range(0, T, args.chunk)):
        c = list(range(c0, min(c0 + args.chunk, T))); c = c[:len(c) - len(c) % 2]
        if len(c) < args.chunk // 2: continue
        meta_v = VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord')
        inp = proc(text=[tmpl], videos=[np.ascontiguousarray(arr[c])], video_metadata=[meta_v], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to('cuda')
        with torch.no_grad():
            o = model.model(**inp, output_hidden_states=True, use_cache=False)
        m = (inp['input_ids'][0] == VTOK)
        hs = torch.stack([o.hidden_states[l][0][m].float().mean(0) for l in LAYERS])
        E.append(hs.cpu().numpy().astype(np.float16)); V.append(v); K.append(k)
        labs = LAB.get(v, []); t0s, t1s = c[0] * fps, (c[-1] + 1) * fps; cov = {}
        for L in labs:
            ov = max(0, min(L['end'], t1s) - max(L['start'], t0s))
            if ov > 0: cov[L['label']] = cov.get(L['label'], 0) + ov
        SPL.append(json.dumps(cov))
    if vi % 20 == 0: print(vi, len(vids), len(E), flush=True)
np.savez(out, emb=np.stack(E), video=np.array(V), seg=np.array(K), cover=np.array(SPL), fps=np.array([0]), layers=np.array(LAYERS))
print('done', len(E))
