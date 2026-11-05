"""Alternative teacher: instead of asking for timestamps over the whole video, ask the video model what the person is doing in each short clip
(8 s, 1 fps), then group clips by the text of the answer (exact name, or text-embedding similarity). Breakfast cam01 P09-P15."""
import os, sys, json, glob, time, argparse, numpy as np, torch, torch.nn.functional as F, pandas as pd
from transformers import AutoProcessor, AutoModelForImageTextToText, AutoTokenizer, AutoModel
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.cluster import AgglomerativeClustering
ap = argparse.ArgumentParser(); ap.add_argument('--model', default='/data/gpfs/projects/punim2888/models/Qwen3.5-9B'); ap.add_argument('--out'); ap.add_argument('--clip', type=int, default=8)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True); DEV = 'cuda'
BF = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/breakfast'
proc = AutoProcessor.from_pretrained(args.model)
model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
ann = pd.concat([pd.read_parquet(f) for f in glob.glob(BF + '/data/*.parquet')]); ann = ann[ann.camera == 'cam01'].drop_duplicates('video_path')
LAB = {os.path.basename(r['video_path']).replace('.avi', ''): list(r['labels']) for _, r in ann.iterrows()}
Q = "What is the person doing in this clip? Answer with a short verb phrase (verb + object) naming the specific action."
tq = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': Q}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
vids = sorted(p for p in glob.glob(f'{BF}/videos/*/cam01/*.avi') if os.path.basename(p)[:3] in {f'P{i:02d}' for i in range(9, 16)})
R = []
for p in vids:
    v = os.path.basename(p)[:-4]; vr = VideoReader(p, ctx=cpu(0)); fps0 = vr.get_avg_fps(); n = len(vr); dur = n / fps0
    idx = [min(n - 1, int(round(x * fps0))) for x in np.arange(0.5, dur, 1.0)]
    arr = torch.from_numpy(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2).float()
    arr = F.interpolate(arr, size=(240, 320), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy(); T = len(arr)
    gt_sec = [None] * T
    for a in LAB[v]:
        for t in range(int(a['start'] / fps0), min(T, int(np.ceil(a['end'] / fps0)))): gt_sec[t] = a['label']
    clips = []
    for c0 in range(0, T, args.clip):
        c = list(range(c0, min(c0 + args.clip, T))); c = c[:len(c) - len(c) % 2]
        if len(c) < 2: continue
        meta = VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord')
        inp = proc(text=[tq], videos=[np.ascontiguousarray(arr[c])], video_metadata=[meta], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to(DEV)
        with torch.no_grad(): o = model.generate(**inp, max_new_tokens=16, do_sample=False)
        ans = proc.tokenizer.decode(o[0, inp['input_ids'].shape[1]:], skip_special_tokens=True).strip().lower().rstrip('.')
        gs = [gt_sec[t] for t in c if gt_sec[t] is not None]; top = max(set(gs), key=gs.count) if gs else None
        clips.append(dict(start=c0, ans=ans, gt=top, gt_share=gs.count(top) / len(c) if gs else 0))
    R.append(dict(video=v, clips=clips)); print(v, len(clips), [x['ans'] for x in clips][:6], flush=True)
json.dump(R, open(args.out, 'w'))
# text-embedding grouping
del model; torch.cuda.empty_cache()
EM = 'BAAI/bge-large-en-v1.5'; tk = AutoTokenizer.from_pretrained(EM, cache_dir='/data/gpfs/projects/punim2888/models'); em = AutoModel.from_pretrained(EM, cache_dir='/data/gpfs/projects/punim2888/models').to(DEV).eval()
def embed(xs):
    b = tk(xs, padding=True, truncation=True, return_tensors='pt').to(DEV)
    with torch.no_grad(): return F.normalize(em(**b).last_hidden_state[:, 0], dim=-1).cpu().numpy()
res = {}
for r in R:
    cl = [x for x in r['clips'] if x['gt'] is not None and x['gt_share'] >= 0.5]
    if len(cl) < 2: continue
    g = [x['gt'] for x in cl]; a = [x['ans'] for x in cl]
    res.setdefault('exact answer text', []).append(ARI(g, a))
    E = embed(a)
    for th in [0.1, 0.2, 0.3]:
        lab = AgglomerativeClustering(n_clusters=None, distance_threshold=th, metric='cosine', linkage='average').fit_predict(E) if len(set(a)) > 1 else [0] * len(a)
        res.setdefault(f'text embedding, cosine distance {th}', []).append(ARI(g, lab))
    res.setdefault('every clip separate', []).append(ARI(g, list(range(len(g)))))
    res.setdefault('one group', []).append(ARI(g, [0] * len(g)))
print(f'== {args.model.split("/")[-1]}, clip {args.clip} s, videos {len(res["one group"])}, clips with >=50% majority action: {sum(1 for r in R for x in r["clips"] if x["gt"] is not None and x["gt_share"] >= 0.5)}')
for k, v in res.items(): print(f'   ARI {k:40s} {np.mean(v):.3f}')
json.dump({k: float(np.mean(v)) for k, v in res.items()}, open(args.out.replace('.json', '_summary.json'), 'w'))
print('ALL_DONE', flush=True)
