"""ovo-45 (2026-11-02): frame repetition causal test on EC-Bench counting (Qwen3.5-9B), lvu-07 'C1std' input
(annotated 30-s segments E + the same number of distractor segments D, same seeded choice as run_oracle_gen.build_segments; 1 fps,
448 px wide; each segment one labelled video clip; video first, then 'Question: ... Answer with a single integer only.'; greedy, 16 tokens).
Conditions (same segments, same prompt):
  base  as lvu-07 C1std
  inst  every frame inside an annotated instance appears twice in a row (same timestamp index, so time labels stay true)
  gap   the same total number of extra copies, placed on non-instance frames: first inside the same segment, spread evenly over its
        non-instance frames; any remainder spread evenly over the non-instance frames of all segments (distractors included)
Only instance-level questions (number of intervals == answer, no interval with end < start)."""
import os, sys, json, re, time, math, hashlib, argparse
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from concurrent.futures import ThreadPoolExecutor
EB = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench'
SEG = 30; FPS = 1.0; W = 448
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--model', default='/data/gpfs/projects/punim2888/models/Qwen3.5-9B')
args = ap.parse_args()
Q = [json.loads(l) for l in open(f'{EB}/data/ec_count_q.jsonl')]
Q = [q for q in Q if str(q['answer']).strip().isdigit() and len(q['intervals']) == int(q['answer']) and all(b >= a for a, b in q['intervals'])]
print('instance-level questions', len(Q), flush=True)
Q = sorted(Q, key=lambda q: (q['video'], q['qid']))
vids = sorted({q['video'] for q in Q}); vpart = {v: i % args.nparts for i, v in enumerate(vids)}
Q = [q for q in Q if vpart[q['video']] == args.part]
if args.smoke: Q = Q[:args.smoke]
DONE = set()
if os.path.exists(args.out):
    for l in open(args.out):
        try: DONE.add(json.loads(l)['qid'])
        except Exception: pass
Q = [q for q in Q if q['qid'] not in DONE]
proc = AutoProcessor.from_pretrained(args.model)
model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='auto').eval()
DEV = model.get_input_embeddings().weight.device
def mmss(s): s = int(s); return f"{s//60:02d}:{s%60:02d}"
FD = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r45/frames'   # written by dec45.py (CPU, same pipeline as cache_frames.py)
_meta = {}
def vmeta(v):
    if v not in _meta:
        if os.path.exists(f'{EB}/data/frames1fps/{v}.npy'): _meta[v] = ('cache', json.load(open(f'{EB}/data/frames1fps/{v}.json')))
        else: _meta[v] = ('sub', json.load(open(f'{FD}/{v}.json')))
    return _meta[v]
def load_frames(v, secs_int):
    kind, mj = vmeta(v)
    if kind == 'cache': return np.ascontiguousarray(np.load(f'{EB}/data/frames1fps/{v}.npy', mmap_mode='r')[secs_int])
    pos = {t: j for j, t in enumerate(mj['secs'])}; return np.ascontiguousarray(np.load(f'{FD}/{v}.npy', mmap_mode='r')[[pos[t] for t in secs_int]])
def build_segments(q, dur):   # verbatim logic of run_oracle_gen.build_segments
    nseg = int(math.ceil(dur / SEG)); E = set()
    for a, b in q['intervals']:
        for k in range(int(a) // SEG, int(max(b - 1, a)) // SEG + 1):
            if k < nseg: E.add(k)
    E = sorted(E)
    cand = [k for k in range(nseg) if all(abs(k - e) >= 2 for e in E)]
    rng = np.random.default_rng(int(hashlib.md5(q['qid'].encode()).hexdigest()[:8], 16))
    D = sorted(rng.choice(cand, size=min(len(E), len(cand)), replace=False).tolist()) if cand else []
    return E, D, sorted(E + D)
def seg_ints(k, dur): return list(range(k * SEG, min((k + 1) * SEG, int(dur))))
def even_pick(pool, n):
    if n <= 0 or not pool: return []
    if n >= len(pool): return list(pool)
    return [pool[int(i)] for i in np.floor((np.arange(n) + 0.5) * len(pool) / n)]
def plan(q, dur, S):
    """per segment: list of (second, copies) for base / inst / gap; returns dict cond -> {k: [seconds in order, duplicates adjacent]}."""
    inst = lambda t: any(a <= t <= b for a, b in q['intervals'])
    segs = {k: seg_ints(k, dur) for k in S}; ninst = {k: sum(inst(t) for t in segs[k]) for k in S}; ntot = sum(ninst.values())
    extra = {k: {} for k in S}; rem = 0
    for k in S:
        pool = [t for t in segs[k] if not inst(t)]; pick = even_pick(pool, ninst[k]); rem += ninst[k] - len(pick)
        for t in pick: extra[k][t] = extra[k].get(t, 0) + 1
    while rem > 0:
        pool = [(k, t) for k in S for t in segs[k] if not inst(t)]
        if not pool: break
        pick = even_pick(pool, min(rem, len(pool))); rem -= len(pick)
        for k, t in pick: extra[k][t] = extra[k].get(t, 0) + 1
    out = {'base': {k: segs[k] for k in S}, 'inst': {k: [u for t in segs[k] for u in ([t, t] if inst(t) else [t])] for k in S},
           'gap': {k: [u for t in segs[k] for u in [t] * (1 + extra[k].get(t, 0))] for k in S}}
    nadd = {c: sum(len(v) for v in out[c].values()) - sum(len(v) for v in out['base'].values()) for c in out}
    return out, ntot, nadd, rem
def chat(content): return proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
def first_int(s): m = re.search(r'-?\d+', s or ''); return m.group(0) if m else ''
@torch.no_grad()
def gen(content, vids_, metas, max_new=16):
    inp = proc(text=[chat(content)], videos=vids_, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to(DEV)
    out = model.generate(**inp, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None, return_dict_in_generate=True)
    seq = out.sequences[0, inp['input_ids'].shape[1]:]; txt = re.sub(r'</?think>', '', proc.tokenizer.decode(seq, skip_special_tokens=True)).strip()
    return txt, int(inp['input_ids'].shape[1])
def prep_q(q):
    dur = float(vmeta(q['video'])[1]['duration']); E, Dd, S = build_segments(q, dur)
    need = sorted({t for k in S for t in seg_ints(k, dur)}); fr = load_frames(q['video'], need); idx = {t: j for j, t in enumerate(need)}
    return dur, E, Dd, S, fr, idx
EX = ThreadPoolExecutor(3); fut = {}
def submit(j):
    if j < len(Q) and j not in fut: fut[j] = EX.submit(prep_q, Q[j])
for j in range(3): submit(j)
fo = open(args.out, 'a'); print('part', args.part, 'questions', len(Q), flush=True)
for j, q in enumerate(Q):
    t0 = time.time(); dur, E, Dd, S, fr, idx = fut.pop(j).result(); submit(j + 3); tdec = time.time() - t0
    P, ntot, nadd, rem = plan(q, dur, S); qq = q['question']
    def rng_lab(k): return f"{mmss(k*SEG)}-{mmss(min((k+1)*SEG, dur))}"
    rec = dict(qid=q['qid'], video=q['video'], gt=int(q['answer']), intervals=q['intervals'], duration=dur, E=E, D=Dd, S=S, n_inst_frames=ntot, n_added=nadd, gap_unplaced=rem)
    for c in ['base', 'inst', 'gap']:
        content = [{'type': 'text', 'text': f"Below are {len(S)} short clips taken from a much longer video, in time order. Each clip is labelled with its time range; the rest of the video is not shown."}]
        for i, k in enumerate(S): content += [{'type': 'text', 'text': f"Clip {i+1} ({rng_lab(k)}):"}, {'type': 'video'}]
        content += [{'type': 'text', 'text': f"Question: {qq}\nAnswer with a single integer only."}]
        vv = [np.ascontiguousarray(fr[[idx[t] for t in P[c][k]]]) for k in S]
        mm = [VideoMetadata(total_num_frames=int(dur), fps=FPS, frames_indices=[int(t) for t in P[c][k]], duration=dur, video_backend='torchcodec') for k in S]
        o, L = gen(content, vv, mm); rec[c + '_out'] = o; rec[c] = first_int(o); rec[c + '_len'] = L
    rec['sec'] = round(time.time() - t0, 1); rec['sec_wait_decode'] = round(tdec, 1)
    fo.write(json.dumps(rec) + '\n'); fo.flush()
    print('done', q['qid'], 'gt', q['answer'], {c: rec[c] for c in ['base', 'inst', 'gap']}, 'added', nadd, 'len', [rec[c + '_len'] for c in ['base', 'inst', 'gap']],
          't %.0f dec-wait %.0f' % (rec['sec'], tdec), flush=True)
print('ALL_DONE', flush=True)
