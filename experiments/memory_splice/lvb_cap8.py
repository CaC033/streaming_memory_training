"""ovo-10: self-captions per 8-s unit (otherwise as lvb_cap.py, md5 of the copy used: see report). Each 8 s unit (8 frames at 1 fps, 320x240,
same frame times 0.5, 1.5, ... s as lvb_cap.py) is described by Qwen3.5-9B in a context holding only that unit (fresh state), no question.
Greedy, <= 80 new tokens. Same prompt as lvb_cap.py except the clip length word ('16-second' -> '8-second').
Saves per video (atomic write): chunk_times (seconds), captions, timing. Timing: the first 4 units are generated one at a time
(single-unit latency); the rest in batches of equal frame count (throughput).
Videos: all 103 LVBench videos of ovo_bench/data/lvb_full_stream.jsonl, split into --nparts parts balanced by duration, or --videos a:b:c."""
import os, json, time, argparse, numpy as np, torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--videos', default=''); ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--max_chunks', type=int, default=0); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--qfile', default='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/lvb_full_stream.jsonl')
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
MODEL = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
proc = AutoProcessor.from_pretrained(MODEL); proc.tokenizer.padding_side = 'left'
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; CH = 8
PROMPT = ('Describe this 8-second clip from a longer video in 2-3 sentences. Mention the people, objects, actions, the setting, '
          'and any visible text or numbers. Be factual and specific.')
txt = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': PROMPT}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
GPU = torch.cuda.get_device_name(0)
if args.videos: vids = args.videos.split(':')
else:
    Q = [json.loads(l) for l in open(args.qfile)]; dur = {}
    for x in Q: dur[x['video_rel']] = float(x['duration'])
    order = sorted(dur, key=lambda v: (-dur[v], v)); load = [0.0] * args.nparts; assign = [[] for _ in range(args.nparts)]
    for v in order:
        j = int(np.argmin(load)); assign[j].append(v); load[j] += dur[v]
    vids = assign[args.part]
print('videos', len(vids), 'gpu', GPU, flush=True)
def gen(frames_list):
    metas = [VideoMetadata(total_num_frames=len(f), fps=1.0, frames_indices=list(range(len(f))), duration=float(len(f)), video_backend='decord') for f in frames_list]
    inp = proc(text=[txt] * len(frames_list), videos=[np.ascontiguousarray(f) for f in frames_list], video_metadata=metas, do_sample_frames=False,
               size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt', padding=True)
    inp = {k: (v.to('cuda') if hasattr(v, 'to') else v) for k, v in dict(inp).items()}; inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    with torch.no_grad(): out = model.generate(**inp, max_new_tokens=80, do_sample=False)
    return [proc.tokenizer.decode(o[inp['input_ids'].shape[1]:], skip_special_tokens=True).strip() for o in out]
for v in vids:
    fo = f'{args.out}/{v}.json'
    if os.path.exists(fo): continue
    t0 = time.time(); vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]; chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    if args.max_chunks: chunks = chunks[:args.max_chunks]
    caps = []; lat = []; t1 = time.time()
    for c in chunks[:4]:
        s = time.time(); caps += gen([arr[c]]); torch.cuda.synchronize(); lat.append(time.time() - s)
    rest = chunks[4:]; t2 = time.time()
    out = {}
    for L in sorted({len(c) for c in rest}):
        ids = [i for i, c in enumerate(rest) if len(c) == L]
        for j in range(0, len(ids), args.bs):
            b = ids[j:j + args.bs]
            for i, cap in zip(b, gen([arr[rest[i]] for i in b])): out[i] = cap
    caps += [out[i] for i in range(len(rest))]; torch.cuda.synchronize(); t3 = time.time()
    rec = dict(video=v, unit_sec=CH, prompt=PROMPT, chunk_times=[(c[0], c[-1] + 1) for c in chunks], captions=caps, sec_latency_single=[round(x, 2) for x in lat],
               sec_per_chunk_batched=round((t3 - t2) / max(1, len(rest)), 3), n_batched=len(rest), sec_batched=round(t3 - t2, 1), sec_single=round(t2 - t1, 1),
               sec_decode=round(t1 - t0, 1), video_frames_1fps=T, gpu=GPU, bs=args.bs, job=os.environ.get('SLURM_JOB_ID', ''),
               n_tokens=[len(proc.tokenizer.encode(x)) for x in caps])
    json.dump(rec, open(fo + '.tmp', 'w')); os.replace(fo + '.tmp', fo)
    print(v, len(chunks), 'units; single-unit latency', rec['sec_latency_single'], 's; batched', rec['sec_per_chunk_batched'], 's/unit', flush=True)
print('ALL_DONE', flush=True)
