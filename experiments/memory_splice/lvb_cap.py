"""Self-captions for the text-TTT memory (LVBench). Each 16 s chunk (same 1 fps 320x240 chunks as the stream) is described by Qwen3.5-9B
in a context holding only that chunk (fresh state). Greedy, <= 80 new tokens. Saves per video: chunk_times, captions, timing.
Timing: the first 4 chunks are generated one at a time (streaming latency per chunk); the rest in batches (throughput)."""
import os, json, time, argparse, numpy as np, torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--bs', type=int, default=16); ap.add_argument('--max_chunks', type=int, default=0)
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
MODEL = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
proc = AutoProcessor.from_pretrained(MODEL); proc.tokenizer.padding_side = 'left'
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; CH = 16
PROMPT = ('Describe this 16-second clip from a longer video in 2-3 sentences. Mention the people, objects, actions, the setting, '
          'and any visible text or numbers. Be factual and specific.')
txt = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': PROMPT}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
vids = args.videos.split(':') if args.videos else sorted({json.loads(l)['video'] for l in open(f'{E}/lvb_mcq76.jsonl')})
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
    # batches need equal frame counts (no padding of video tokens): group by length
    out = {}
    for L in sorted({len(c) for c in rest}):
        ids = [i for i, c in enumerate(rest) if len(c) == L]
        for j in range(0, len(ids), args.bs):
            b = ids[j:j + args.bs]
            for i, cap in zip(b, gen([arr[rest[i]] for i in b])): out[i] = cap
    caps += [out[i] for i in range(len(rest))]; t3 = time.time()
    rec = dict(video=v, chunk_times=[(c[0], c[-1] + 1) for c in chunks], captions=caps, sec_latency_single=[round(x, 2) for x in lat],
               sec_per_chunk_batched=round((t3 - t2) / max(1, len(rest)), 3), sec_decode=round(t1 - t0, 1), n_tokens=[len(proc.tokenizer.encode(x)) for x in caps])
    json.dump(rec, open(fo, 'w')); print(v, len(chunks), 'chunks; single-chunk latency', rec['sec_latency_single'], 's; batched', rec['sec_per_chunk_batched'], 's/chunk', flush=True)
print('ALL_DONE', flush=True)
