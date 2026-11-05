"""ovo-34 step 2: answer with the evidence clip under four conditions, clip encoded once per question:
 (a) clip + question (2 fps 448x336 if b-a <= 120 s, else 1 fps 320x240; exactly the lvb_evonly clips)
 (c) clip + line listing this question's detected occurrences (rc34_lines.line_detected)
 (d) clip + oracle line (correct count from the correct option; for Nth-occurrence questions the annotated evidence time)
 (e) clip + another question's detected list (different video, same family), mapped into this clip, with this question's X.
(b) = detected count -> nearest numeric option, computed offline from the detection rows."""
import os, sys, json, time, math, copy, argparse, glob
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--det'); ap.add_argument('--out'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--maxspan', type=float, default=0)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True); sys.argv = [sys.argv[0]]
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'); sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from rc_common import *
from rc34_lines import *
MCQ = load_mcq(); QS = json.load(open(E + '/ovo_bench/data/rc/q34.json'))
if args.maxspan: QS = [q for q in QS if MCQ[q['id']]['b'] - MCQ[q['id']]['a'] <= args.maxspan]   # pre-registered budget cut
DET = {}
for f in sorted(glob.glob(args.det + '/p*.jsonl')):
    for l in open(f): r = json.loads(l); DET[r['id']] = r
if not args.limit: assert all(q['id'] in DET for q in QS), 'detection incomplete: %d/%d' % (sum(q['id'] in DET for q in QS), len(QS))
QS = [q for q in QS if q['id'] in DET]      # smoke runs (--limit) may use partial detection
fam = lambda k: 'sm' if k == 'count_same_moment' else 'ct'
def donor_of(q):
    el = sorted(r['id'] for r in DET.values() if fam(r['kind']) == fam(q['kind']) and r['video'] != MCQ[q['id']]['video'])
    return el[np.random.default_rng(q['id']).integers(len(el))]
vids = sorted({MCQ[q['id']]['video'] for q in QS}); myv = set(v for i, v in enumerate(vids) if i % args.nparts == args.part)
todo = sorted([q for q in QS if MCQ[q['id']]['video'] in myv], key=lambda q: (MCQ[q['id']]['video'], q['id']))
done = set(json.loads(l)['id'] for l in open(args.out)) if os.path.exists(args.out) else set()
todo = [q for q in todo if q['id'] not in done]
if args.limit: todo = todo[:args.limit]
jobs = []
for q in todo:
    x = MCQ[q['id']]; a0, b0 = clip_range(x); hi = x['b'] - x['a'] <= 120
    jobs.append((str(q['id']), x['video'], a0, b0, 2.0 if hi else 1.0, 448 if hi else 320, 336 if hi else 240))
pf = Prefetch(jobs, nw=args.workers, ahead=args.workers)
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
fo = open(args.out, 'a'); byid = {q['id']: q for q in todo}; T0 = time.time()
for key, arr, ts in pf:
    t0 = time.time(); q = byid[int(key)]; x = MCQ[q['id']]; det = DET[q['id']]; a0, b0 = clip_range(x)
    assert 'ABCD'.index(x['answer']) == q['gt'], q['id']
    stem, opts = split_q(x['question']); onum = [parse_num(o) for o in opts]
    gt_num = onum[q['gt']] if q['kind'] != 'ordinal_nth' else None
    dn = DET[donor_of(q)]; md = mapped_donor(dn, a0, b0)
    lines = dict(c=line_detected(det, det['X']), d=line_oracle(det, det['X'], gt_num, x['a'], x['b']), e=line_detected(det, det['X'], **md))
    fps = 2.0 if x['b'] - x['a'] <= 120 else 1.0
    r = dict(id=q['id'], video=x['video'], grp=q['grp'], kind=q['kind'], gt=q['gt'], clip='2fps448' if fps == 2.0 else '1fps320', X=det['X'],
             count=count_of(det), opt_nums=onum, gt_num=gt_num, donor=dn['id'], lines=lines, res={})
    S = build_from(arr, ts, fps, x['duration']); cache, mp, r['ntok'] = encode(S)
    r['res']['a'] = ask(S, cache, mp, x['question'])
    for k in ('c', 'd', 'e'):
        if lines[k] is not None: r['res'][k] = ask(S, cache, mp, lines[k] + '\n' + x['question'])
    del cache, S; torch.cuda.empty_cache()
    r['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(r) + '\n'); fo.flush()
print('ALL_DONE', round(time.time() - T0), flush=True)
