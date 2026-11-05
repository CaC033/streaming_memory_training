"""Offline semantic segmentation by the video model itself (teacher candidate). Breakfast cam01, test persons P09-P15.
The model watches the whole video (1 fps, 320x240, frames capped) and writes one line per step: 'start-end: action'. Same name when an action recurs."""
import os, sys, json, glob, re, time, argparse, numpy as np, torch, torch.nn.functional as F, pandas as pd
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
ap = argparse.ArgumentParser(); ap.add_argument('--model', default='/data/gpfs/projects/punim2888/models/Qwen3.5-9B'); ap.add_argument('--out')
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--max_frames', type=int, default=480); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True); DEV = 'cuda'
BF = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/breakfast'
proc = AutoProcessor.from_pretrained(args.model)
model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
ann = pd.concat([pd.read_parquet(f) for f in glob.glob(BF + '/data/*.parquet')]); ann = ann[ann.camera == 'cam01'].drop_duplicates('video_path')
LAB = {os.path.basename(r['video_path']).replace('.avi', ''): list(r['labels']) for _, r in ann.iterrows()}
PROMPT = ("Watch the whole video and split it into its consecutive steps (actions), in time order. The video is sampled at {fps} frame(s) per second and "
          "lasts {dur} seconds. Output one line per step in the form 'start-end: action', with start and end in seconds from the beginning of the video, "
          "covering the whole video without gaps. Use a short verb phrase for each action (for example 'crack egg', 'pour milk'). If the same action happens "
          "again later, use exactly the same name. Output only the lines.")
vids = sorted(p for p in glob.glob(f'{BF}/videos/*/cam01/*.avi') if os.path.basename(p)[:3] in {f'P{i:02d}' for i in range(9, 16)})
vids = [p for i, p in enumerate(vids) if i % args.nparts == args.part]
if args.limit: vids = vids[:args.limit]
done = set(json.loads(l)['video'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a')
LINE = re.compile(r'(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)?\s*[-–to]+\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)?\s*[:：]\s*(.+)')
for p in vids:
    v = os.path.basename(p).replace('.avi', '')
    if v in done or v not in LAB: continue
    t0 = time.time(); vr = VideoReader(p, ctx=cpu(0)); fps0 = vr.get_avg_fps(); n = len(vr); dur = n / fps0
    step = max(1.0, dur / args.max_frames); secs = np.arange(0.5, dur, step); idx = [min(n - 1, int(round(x * fps0))) for x in secs]
    if len(idx) % 2: idx = idx[:-1]; secs = secs[:-1]
    arr = torch.from_numpy(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2).float()
    arr = F.interpolate(arr, size=(240, 320), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
    fps = 1.0 / step
    txt = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': PROMPT.format(fps=round(fps, 3), dur=int(dur))}]}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    meta = VideoMetadata(total_num_frames=len(arr), fps=fps, frames_indices=list(range(len(arr))), duration=float(dur), video_backend='decord')
    inp = proc(text=[txt], videos=[np.ascontiguousarray(arr)], video_metadata=[meta], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to(DEV)
    with torch.no_grad(): out = model.generate(**inp, max_new_tokens=600, do_sample=False)
    gen = proc.tokenizer.decode(out[0, inp['input_ids'].shape[1]:], skip_special_tokens=True)
    segs = []
    for ln in gen.splitlines():
        m = LINE.search(ln.strip())
        if m: segs.append(dict(start=float(m.group(1)), end=float(m.group(2)), action=m.group(3).strip().lower().rstrip('.')))
    gt = [dict(start=a['start'] / fps0, end=a['end'] / fps0, action=a['label']) for a in LAB[v]]   # labels are in original frame units
    rec = dict(video=v, dur=dur, n_frames=len(arr), fps=fps, n_tokens=int(inp['input_ids'].shape[1]), gen=gen, pred=segs, gt=gt, sec=round(time.time() - t0, 1))
    fo.write(json.dumps(rec) + '\n'); fo.flush(); print(v, round(dur), len(arr), rec['n_tokens'], len(segs), len(gt), rec['sec'], flush=True)
    del inp, out; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
