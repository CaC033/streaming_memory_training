"""Text-memory pilot, stage A1: verbalise every 4 s window of each LVBench video (design in the user's screenshot, Steps 1-2).
Window 4 s at 2 fps (8 frames), stride 3 s (1 s overlap), 320x240 (same resolution as our streamed KV runs).
Static gate: thumbnail correlation with the last described window > TAU and in-window motion < DELTA -> skipped (NOOP, no VLM call).
Describer = Qwen3.5-9B (our base model), greedy, two lines: Content / Logic. Output: textmem/cap/<video>.jsonl, one line per window."""
import os, sys, json, time, math, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=12)
ap.add_argument('--bs', type=int, default=24); ap.add_argument('--tau', type=float, default=0.985); ap.add_argument('--delta', type=float, default=0.02)
ap.add_argument('--maxwin', type=int, default=0); ap.add_argument('--videos', default=''); ap.add_argument('--maxnew', type=int, default=110)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
from memc import proc, model, DEV
from decord import VideoReader, cpu
from transformers.video_utils import VideoMetadata
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
OUT = 'textmem/cap'; os.makedirs(OUT, exist_ok=True)
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; dur = {}
for x in Q: dur[x['video']] = x['duration']
vids = sorted(dur, key=lambda v: -dur[v])
# balance total duration across parts (greedy longest-first)
load = [0.0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in vids:
    j = int(np.argmin(load)); assign[j].append(v); load[j] += dur[v]
vids = assign[args.part] if not args.videos else args.videos.split(',')
proc.tokenizer.padding_side = 'left'
WIN, STRIDE, FPS = 4.0, 3.0, 2.0; NF = int(WIN * FPS); SH = int(STRIDE * FPS)
def mmss(t): t = int(t); return f'{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}' if t >= 3600 else f'{t // 60:02d}:{t % 60:02d}'
PROMPT = ("This is a 4-second clip ({a}-{b}) from a long video. Describe it in exactly two lines.\n"
          "Content: the main people, animals or objects, their appearance, any visible text or numbers, and where things are (at most 40 words).\n"
          "Logic: the action under way, what it depends on, how the state is changing, and what is likely to happen next (at most 25 words).")
def thumbs(arr):
    x = torch.from_numpy(arr).float().mean(-1)[:, None]                       # gray
    x = torch.nn.functional.adaptive_avg_pool2d(x, (24, 32)).flatten(1)
    x = x - x.mean(1, keepdim=True); return (x / (x.norm(dim=1, keepdim=True) + 1e-6)).numpy()
def describe(clips, spans):
    texts, metas = [], []
    for (a, b) in spans:
        content = [{'type': 'video'}, {'type': 'text', 'text': PROMPT.format(a=mmss(a), b=mmss(b))}]
        texts.append(proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + 'Content:')
        metas.append(VideoMetadata(total_num_frames=NF, fps=FPS, frames_indices=list(range(NF)), duration=WIN, video_backend='decord'))
    inp = proc(text=texts, videos=clips, video_metadata=metas, do_sample_frames=False, padding=True,
               size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    inp = {k: v.to(DEV) for k, v in inp.items()}; inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=args.maxnew, do_sample=False, temperature=None, top_p=None, top_k=None)
    return ['Content:' + t for t in proc.tokenizer.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)]
def parse(t):
    c = l = ''
    for line in t.strip().split('\n'):
        s = line.strip().lstrip('*').strip()
        if s.lower().startswith('content'): c = s.split(':', 1)[-1].strip(' *')
        elif s.lower().startswith('logic'): l = s.split(':', 1)[-1].strip(' *')
    if not c and not l: c = t.strip().replace('\n', ' ')
    return c, l
for v in vids:
    fn = f'{OUT}/{v}.jsonl'
    if os.path.exists(fn) and open(fn).read().endswith('"END"}\n'): continue
    t0 = time.time(); vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fv = vr.get_avg_fps(); n = len(vr)
    D = dur[v]; K = int((D - 1e-6) * FPS); ts = 0.25 + 0.5 * np.arange(K); idx = [min(n - 1, int(round(t * fv))) for t in ts]
    arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); del vr
    TH = thumbs(arr); nwin = (K - NF) // SH + 1
    if args.maxwin: nwin = min(nwin, args.maxwin)
    rows, last, todo = [], None, []
    for s in range(nwin):
        f0 = s * SH; th = TH[f0:f0 + NF]; d = th.mean(0); d = d / (np.linalg.norm(d) + 1e-6)
        motion = float(1 - min((th[i] * th[i + 1]).sum() for i in range(NF - 1)))
        sim = float((d * last).sum()) if last is not None else -1.0
        skip = bool(sim > args.tau and motion < args.delta)
        if not skip: last = d; todo.append(s)
        rows.append(dict(s=s, t0=s * STRIDE, t1=s * STRIDE + WIN, sim=round(sim, 4), motion=round(motion, 4), skip=skip, content='', logic=''))
    tdec = time.time() - t0
    for i in range(0, len(todo), args.bs):
        ss = todo[i:i + args.bs]
        outs = describe([np.ascontiguousarray(arr[s * SH:s * SH + NF]) for s in ss], [(rows[s]['t0'], rows[s]['t1']) for s in ss])
        for s, o in zip(ss, outs): rows[s]['content'], rows[s]['logic'] = parse(o); rows[s]['raw'] = o
    with open(fn + '.tmp', 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
        f.write(json.dumps(dict(video=v, duration=D, nwin=nwin, ndesc=len(todo), sec=round(time.time() - t0, 1), sec_decode=round(tdec, 1), tau=args.tau, delta=args.delta, END='END')) + '\n')
    os.replace(fn + '.tmp', fn)
    print(v, f'{D/60:.0f} min', nwin, 'windows', len(todo), 'described', f'{time.time() - t0:.0f}s', flush=True)
print('ALL_DONE', flush=True)

