"""LVBench failure analysis (76 local videos, 1114 MCQ). Hypotheses (stated before running):
 H1 distraction: many full-KV errors happen because the evidence is buried; evidence-only input beats full KV and fixes >=25% of full-KV errors
    (falsified if evidence-only <= full + 0.02 or fixes <15%).
 H2 integration: errors left with evidence-only concentrate in long spans (>10 min) and counting / summarization.
 H3 perception: short-span questions still wrong with evidence-only improve at 2 fps / 448 px.
Conditions per question (all with absolute timestamps in the video metadata, same prompt as lvb_store.py):
 question only (no video) | evidence interval [a-5, b+5] at 1 fps 320x240 (matches the streamed full-KV run) |
 for spans <= 120 s also the evidence interval at 2 fps, 448x336. Full KV / window results come from results/lvb_store."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=4)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True); sys.argv = [sys.argv[0]]
from memc3 import *
from decord import VideoReader, cpu
from transformers.video_utils import VideoMetadata
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; CH = 16; MARGIN = 5
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
vids = [v for i, v in enumerate(sorted(byv)) if i % args.nparts == args.part]
done = set(json.loads(l)['uid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a')
def build_clip(vr, fps_v, n, t0, t1, fps, dur):
    ts = np.arange(t0 + 0.5 / fps, t1, 1.0 / fps); idx = [min(n - 1, int(round(t * fps_v))) for t in ts]
    arr = np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0)
    ab = [int(round(t * fps - 0.5)) for t in ts]                       # absolute frame indices at the sampling fps
    step = int(CH * fps); chunks = [list(range(c, min(c + step, len(arr)))) for c in range(0, len(arr), step)]
    chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@'); tot = int(math.ceil(dur * fps)) + 1
    vids_ = [np.ascontiguousarray(arr[c]) for c in chunks]
    metas = [VideoMetadata(total_num_frames=tot, fps=fps, frames_indices=[ab[i] for i in c], duration=float(dur), video_backend='decord') for c in chunks]
    inp = proc(text=[pre], videos=vids_, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    inp = dict(inp); inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=len(arr)))
def run_clip(S, q):
    with torch.no_grad():
        P = S['P']; cache = fwd(S, 0, P, None)
        for k in range(len(S['spans'])):
            a, b = S['spans'][k]; cache = fwd(S, a, b, cache, [k]); S['VC'].pop(k, None)
        mp = maxpos(S, len(S['spans']) - 1); lg = answer(S, cache, mp, q)[0][:4].log_softmax(0).cpu().numpy().round(4).tolist()
        ntok = int(cache.layers[FULL[0]].keys.shape[2]); del cache; torch.cuda.empty_cache(); return lg, ntok
def text_only(q):
    content = [{'type': 'text', 'text': q + "\nAnswer with the option's letter from the given choices directly."}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = torch.tensor(proc.tokenizer.encode(tmpl, add_special_tokens=False), device=DEV)[None]
    with torch.no_grad(): lg = model.lm_head(lm(input_ids=ids).last_hidden_state[:, -1])[0].float()
    return torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in LETTERS])[:4].log_softmax(0).cpu().numpy().round(4).tolist()
for v in vids:
    todo = [x for x in byv[v] if x['uid'] not in done]
    if not todo: continue
    vr1 = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); vr2 = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=448, height=336)
    fps_v = vr1.get_avg_fps(); n = len(vr1)
    for x in todo:
        t0 = time.time(); dur = x['duration']; a0, b0 = max(0.0, x['a'] - MARGIN), min(dur, x['b'] + MARGIN)
        if b0 - a0 < 4: b0 = min(dur, a0 + 4)
        r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=dur, qtype=x['qtype'], res={}, ntok={})
        r['res']['question only'] = text_only(x['question'])
        S = build_clip(vr1, fps_v, n, a0, b0, 1.0, dur); r['res']['evidence only, 1 fps, 320x240'], r['ntok']['ev1'] = run_clip(S, x['question']); del S
        if x['b'] - x['a'] <= 120:
            S = build_clip(vr2, fps_v, n, a0, b0, 2.0, dur); r['res']['evidence only, 2 fps, 448x336'], r['ntok']['ev2'] = run_clip(S, x['question']); del S
        r['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(r) + '\n'); fo.flush()
    print(v, len(todo), flush=True); del vr1, vr2; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
