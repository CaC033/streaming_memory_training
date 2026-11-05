"""ovo-35 option shuffle (LVBench, Qwen3.5-9B). Evidence clip 1 fps 320x240 [a-5, b+5] exactly as memory_splice/lvb_evonly.py
(the run whose picks are saved as 'EV1'). Per question the clip is encoded once; then the question is answered with the
original option order and with two fixed permutations. Question-only (no video) is answered with the same three orders.
Permutations (new letter j shows original option PERM[j]); both are derangements and differ from each other at every letter."""
import os, sys, json, time, math, copy, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--maxspan', type=float, default=0)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True); sys.argv = [sys.argv[0]]
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'); sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from rc_common import *
PERMS = {'orig': [0, 1, 2, 3], 'p1': [1, 3, 0, 2], 'p2': [2, 0, 3, 1]}
for k in ('p1', 'p2'): assert all(PERMS[k][j] != j for j in range(4))
assert all(PERMS['p1'][j] != PERMS['p2'][j] for j in range(4))
MCQ = load_mcq(); QS = json.load(open(E + '/ovo_bench/data/rc/q35.json'))
vids = sorted({MCQ[q['id']]['video'] for q in QS}); myv = set(v for i, v in enumerate(vids) if i % args.nparts == args.part)
todo = sorted([q for q in QS if MCQ[q['id']]['video'] in myv], key=lambda q: (MCQ[q['id']]['video'], q['id']))
done = set(json.loads(l)['id'] for l in open(args.out)) if os.path.exists(args.out) else set()
todo = [q for q in todo if q['id'] not in done]
if args.maxspan: todo = [q for q in todo if MCQ[q['id']]['b'] - MCQ[q['id']]['a'] <= args.maxspan]   # budget cut, declared in report
if args.limit: todo = todo[:args.limit]
jobs = []
for q in todo:
    x = MCQ[q['id']]; a0, b0 = clip_range(x); jobs.append((str(q['id']), x['video'], a0, b0, 1.0, 320, 240))
pf = Prefetch(jobs, nw=args.workers, ahead=args.workers)          # fork before CUDA
from memc3 import *
from transformers.video_utils import VideoMetadata
CH = 16
def build_from(arr, ts, fps, dur):
    """Post-decode part of lvb_evonly.build_clip, unchanged."""
    ab = [int(round(t * fps - 0.5)) for t in ts]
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
@torch.no_grad()
def encode(S):
    cache = fwd(S, 0, S['P'], None)
    for k in range(len(S['spans'])):
        a, b = S['spans'][k]; cache = fwd(S, a, b, cache, [k]); S['VC'].pop(k, None)
    return cache, maxpos(S, len(S['spans']) - 1), int(cache.layers[FULL[0]].keys.shape[2])
@torch.no_grad()
def ask(S, cache, mp, q):
    c2 = copy.deepcopy(cache); lg = answer(S, c2, mp, q)[0][:4].log_softmax(0).cpu().numpy().round(4).tolist(); del c2; return lg
def text_only(q):
    content = [{'type': 'text', 'text': q + "\nAnswer with the option's letter from the given choices directly."}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = torch.tensor(proc.tokenizer.encode(tmpl, add_special_tokens=False), device=DEV)[None]
    with torch.no_grad(): lg = model.lm_head(lm(input_ids=ids).last_hidden_state[:, -1])[0].float()
    return torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in LETTERS])[:4].log_softmax(0).cpu().numpy().round(4).tolist()
fo = open(args.out, 'a'); byid = {q['id']: q for q in todo}; T0 = time.time()
for key, arr, ts in pf:
    t0 = time.time(); q = byid[int(key)]; x = MCQ[q['id']]; stem, opts = split_q(x['question']); assert len(opts) == 4, (q['id'], len(opts))
    assert 'ABCD'.index(x['answer']) == q['gt'], q['id']
    r = dict(id=q['id'], video=x['video'], grp=q['grp'], gt=q['gt'], perms=PERMS, res={}, nframes=len(arr), roundtrip=join_q(stem, opts) == x['question'])
    S = build_from(arr, ts, 1.0, x['duration']); cache, mp, r['ntok'] = encode(S)
    for k, P in PERMS.items():
        qq = x['question'] if k == 'orig' else join_q(stem, [opts[j] for j in P])
        r['res']['clip:' + k] = ask(S, cache, mp, qq); r['res']['qo:' + k] = text_only(qq)
    del cache, S; torch.cuda.empty_cache()
    r['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(r) + '\n'); fo.flush()
print('ALL_DONE', round(time.time() - T0), flush=True)
