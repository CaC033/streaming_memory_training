"""OVO-Bench 1,468 MCQ, frozen Qwen3.5-9B, offline references (DeltaS appendix B / SimpleStream):
  recent4  last 8 frames at 2 fps (4 s) before the question time
  recent8  last 16 frames at 2 fps (8 s)
  qonly    question and options only, no video
Frames keep the source aspect ratio, capped at 786,432 px per frame (768 tokens per 2-frame group), sides multiples of 32, never upscaled.
Same prompt and letter scoring as ovo_stream.py; timestamps absolute (frame index / 2 fps).
"""
import os, sys, json, time, math, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--ids', default='', help='comma-separated question ids (smoke)')
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--prompt', default='ours', choices=['ours', 'official'])
ap.add_argument('--align', default='chunk', choices=['chunk', 'end'], help='end: last frame at the question time (frames every 0.5 s back from t)')
args = ap.parse_args(); OUT = os.path.abspath(args.out); os.makedirs(os.path.dirname(OUT), exist_ok=True)
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc3 import *
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
Q = [json.loads(l) for l in open(f'{B}/data/ovo_mcq_rtbt.jsonl')]
for x in Q: assert LETTERS[x['gt']] == x['gt_letter'] and len(x['options']) <= len(LETTERS)
if args.ids:
    assert 'smoke' in OUT
    keep = set(int(i) for i in args.ids.split(',')); Q = [x for x in Q if x['id'] in keep]
else: Q = [x for i, x in enumerate(sorted(Q, key=lambda x: (x['video_rel'], x['id']))) if i % args.nparts == args.part]
TXT0 = 'The following is a video stream, shown in time order.'
SUF = "\nAnswer with the option's letter from the given choices directly."
CAPPX = 768 * 32 * 32
BR = "\nQuestion: {}\nOptions:\n{}\n\nRespond only with the letter corresponding to your chosen option (e.g., A, B, C). \nDo not include any additional text or explanation in your response.\n"   # OVO-Bench constant.py BR_PROMPT_TEMPLATE
def qofficial(x): return BR.format(x['question'], '; '.join(f'{chr(65 + i)}. {o}' for i, o in enumerate(x['options'])) + ';')
def nvis(t): return max(1, int(math.floor(float(t) + 1e-6)))
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
def dims(w, h):
    s = min(1.0, math.sqrt(CAPPX / (w * h))); return max(32, int(w * s // 32) * 32), max(32, int(h * s // 32) * 32)
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: r = json.loads(l)
        except Exception: continue
        done.add((r['id'], r['cond']))
fo = open(OUT, 'a')
@torch.no_grad()
def score(x, frames=None, k0=None, fidx=None):
    if frames is None: content = [{'type': 'text', 'text': '@@Q@@'}]
    else: content = [{'type': 'text', 'text': TXT0}, {'type': 'video'}, {'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    text = tmpl.replace('@@Q@@', '\n' + qtext(x) + SUF) if frames is not None else tmpl.replace('@@Q@@', qtext(x) + SUF)
    if args.prompt == 'official': text = tmpl.replace('@@Q@@', qofficial(x))
    if frames is None: inp = proc(text=[text], return_tensors='pt')
    else:
        n = len(frames); fi = fidx if fidx is not None else list(range(2 * k0, 2 * k0 + n))
        meta = VideoMetadata(total_num_frames=max(fi) + 2, fps=2.0, frames_indices=fi, duration=(max(fi) + 2) / 2.0, video_backend='decord')
        inp = proc(text=[text], videos=[frames], video_metadata=[meta], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    inp = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in dict(inp).items()}
    if 'pixel_values_videos' in inp: inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    lg = model(**inp).logits[0, -1].float()
    s = torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in LETTERS])[:len(x['options'])].cpu()
    return s, int(inp['input_ids'].shape[1])
vr_cache = {}
for j, x in enumerate(Q):
    nv = nvis(x['realtime'])
    for name, nch in [('qonly', 0), ('recent4', 4), ('recent8', 8)]:
        if (x['id'], name + ('' if args.prompt == 'ours' else '_official') + ('_end' if args.align == 'end' else '')) in done: continue
        if nch == 0: s, ntok = score(x); k0 = None
        else:
            k0 = max(0, nv - nch); times = [k + d for k in range(k0, nv) for d in (0.0, 0.5)]
            if args.align == 'end':
                t_end = min(float(x['realtime']), float(x['duration']) - 0.05); times = [max(0.0, t_end - 0.5 * j) for j in range(2 * nch - 1, -1, -1)]
                k0 = None; idx2 = [int(round(t * 2)) for t in times]
            W_, H_ = dims(x['w'], x['h'])
            if x['video'] not in vr_cache: vr_cache.clear(); vr_cache[x['video']] = VideoReader(x['video'], ctx=dcpu(0), width=W_, height=H_)
            vr = vr_cache[x['video']]; fps = vr.get_avg_fps(); n = len(vr)
            frames = vr.get_batch([min(n - 1, int(round(t * fps))) for t in times]).asnumpy()
            s, ntok = score(x, np.ascontiguousarray(frames), k0, idx2 if args.align == 'end' else None)
        pred = int(s.argmax())
        fo.write(json.dumps(dict(kind='q', cond=name + ('' if args.prompt == 'ours' else '_official') + ('_end' if args.align == 'end' else ''), reading='main', id=x['id'], task=x['task'], track=x['track'], video=x['video_rel'], realtime=x['realtime'],
                                 nvis=nv, n_tokens=ntok, logits=[round(float(t), 4) for t in s], pred=pred, gt=x['gt'], correct=int(pred == x['gt']))) + '\n'); fo.flush()
    if j % 50 == 0: print(j, len(Q), flush=True)
fo.close(); print('ALL_DONE', flush=True)
os._exit(0)   # decord readers can corrupt the heap at interpreter shutdown; all rows are already written
