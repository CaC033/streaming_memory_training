"""ovo-34 step 1: per-2-second detection over the evidence interval [a-5, b+5] (2 fps, 448x336, 4 frames per window).
The target X is written by the same model (Qwen3.5-9B, greedy) from the question stem with a fixed prompt (below), never edited by hand.
Cross-time kinds (repeated events, semantic units, Nth occurrence): P(yes) for 'does X appear or happen in this clip'.
Same-moment counting: per-window count = most likely single digit 0-9 for 'how many X are visible'."""
import os, sys, json, time, math, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--maxspan', type=float, default=0); ap.add_argument('--bs', type=int, default=32)
ap.add_argument('--piece', type=float, default=300.0)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True); sys.argv = [sys.argv[0]]
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'); sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from rc_common import *
EXTRACT_EVENT = ("Here is a question about a video:\n{stem}\n\nTo answer it, one must find every occurrence of one kind of event or item in the video "
                 "(for example each time something happens, or each song, news story, dish or person that appears). Write that event or item as a short "
                 "phrase of at most 12 words that can be checked by looking at a 2-second clip, for example 'a player scores a point' or 'a new song starts'. "
                 "Output only the phrase.")
EXTRACT_OBJECT = ("Here is a question about a video:\n{stem}\n\nThe question asks how many of something are present at one moment. Write the thing being "
                  "counted as a short plural noun phrase of at most 8 words, for example 'people on the stage'. Output only the phrase.")
DET_EVENT = "Look at this 2-second video clip. Does the following appear or happen in it: {X}? Answer yes or no."
DET_COUNT = "Look at this 2-second video clip. How many {X} are visible? Answer with a single number."
MCQ = load_mcq(); QS = json.load(open(E + '/ovo_bench/data/rc/q34.json'))
if args.maxspan: QS = [q for q in QS if MCQ[q['id']]['b'] - MCQ[q['id']]['a'] <= args.maxspan]   # pre-registered budget cut
vids = sorted({MCQ[q['id']]['video'] for q in QS}); myv = set(v for i, v in enumerate(vids) if i % args.nparts == args.part)
todo = sorted([q for q in QS if MCQ[q['id']]['video'] in myv], key=lambda q: (MCQ[q['id']]['video'], q['id']))
done = set(json.loads(l)['id'] for l in open(args.out)) if os.path.exists(args.out) else set()
todo = [q for q in todo if q['id'] not in done]
if args.limit: todo = todo[:args.limit]
jobs, npieces = [], {}
for q in todo:
    x = MCQ[q['id']]; a0, b0 = clip_range(x); k = 0; t = a0
    while t < b0 - 1e-6:
        jobs.append((f"{q['id']}_{k}", x['video'], t, min(b0, t + args.piece), 2.0, 448, 336)); t += args.piece; k += 1
    npieces[q['id']] = k
pf = Prefetch(jobs, nw=args.workers, ahead=args.workers + 2)
from memc3 import *
from transformers.video_utils import VideoMetadata
tok = proc.tokenizer
def one(s):
    ids = tok.encode(s, add_special_tokens=False); assert len(ids) == 1, (s, ids); return ids[0]
YES = sorted({one(s) for s in ('Yes', 'yes', ' Yes', ' yes')}); NO = sorted({one(s) for s in ('No', 'no', ' No', ' no')})
DIG = [one(str(d)) for d in range(10)]
@torch.no_grad()
def extract(stem, kind):
    p = (EXTRACT_OBJECT if kind == 'count_same_moment' else EXTRACT_EVENT).format(stem=stem)
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': p}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = torch.tensor(tok.encode(tmpl, add_special_tokens=False), device=DEV)[None]
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=32, do_sample=False)
    s = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip().split('\n')[0].strip().strip('"\'').rstrip('.').strip()
    return s
@torch.no_grad()
def detect(clips, prompt, kind):
    nf = len(clips[0]); assert all(len(c) == nf for c in clips)
    metas = [VideoMetadata(total_num_frames=nf, fps=2.0, frames_indices=list(range(nf)), duration=nf / 2.0, video_backend='decord') for _ in clips]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': prompt}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = proc(text=[tmpl] * len(clips), videos=[np.ascontiguousarray(c) for c in clips], video_metadata=metas, do_sample_frames=False,
               size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    assert inp['attention_mask'].all()                 # identical lengths, no padding
    inp = {k: v.to(DEV) for k, v in inp.items()}; inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    lg = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    if kind == 'count_same_moment':
        d = lg[:, DIG].log_softmax(-1); return d.argmax(-1).tolist(), d.max(-1).values.exp().round(decimals=3).tolist()
    y = torch.logsumexp(lg[:, YES], -1); n = torch.logsumexp(lg[:, NO], -1)
    return torch.sigmoid(y - n).round(decimals=3).tolist(), None
byid = {q['id']: q for q in todo}; X = {}
for q in todo:
    stem, _ = split_q(MCQ[q['id']]['question']); X[q['id']] = extract(stem, q['kind'])
print('extracted', len(X), flush=True)
fo = open(args.out, 'a'); acc = {}; T0 = time.time()
for key, arr, ts in pf:
    qid, k = map(int, key.split('_')); q = byid[qid]; t0 = time.time()
    A = acc.setdefault(qid, dict(start=[], val=[], conf=[], sec=0.0))
    prompt = (DET_COUNT if q['kind'] == 'count_same_moment' else DET_EVENT).format(X=X[qid])
    wins = []
    for i in range(0, len(arr), 4):
        n = len(arr[i:i + 4]); n = 4 if n == 4 else (2 if n >= 2 else 0)
        if n: wins.append((i, n))
    for n in (4, 2):
        W = [w for w in wins if w[1] == n]
        for j in range(0, len(W), args.bs):
            B = W[j:j + args.bs]; v, cf = detect([arr[i:i + n] for i, _ in B], prompt, q['kind'])
            for (i, _), vv in zip(B, v): A['start'].append(round(ts[i] - 0.25, 2)); A['val'].append(vv)
            if cf: A['conf'] += cf
    A['sec'] += time.time() - t0; A.setdefault('np', 0); A['np'] += 1
    if A['np'] == npieces[qid]:
        o = np.argsort(A['start'], kind='stable'); x = MCQ[qid]; a0, b0 = clip_range(x)
        row = dict(id=qid, video=x['video'], grp=q['grp'], kind=q['kind'], X=X[qid], prompt=prompt, a0=a0, b0=b0,
                   start=[A['start'][i] for i in o], val=[A['val'][i] for i in o], conf=([A['conf'][i] for i in o] if A['conf'] else None), sec=round(A['sec'], 1))
        fo.write(json.dumps(row) + '\n'); fo.flush(); del acc[qid]
print('ALL_DONE', round(time.time() - T0), flush=True)
