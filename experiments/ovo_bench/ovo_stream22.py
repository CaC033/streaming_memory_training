"""ovo_stream22.py (ovo-22): ovo_stream21.py with short-record readings at the same budget (sem_reads22), on saved records (--recload).
Each record line is cut to its time span + first N words (s4 / s8 / s16) or the first 8 words without time (n8); same budget = the lowest-score
store entries are dropped to make room for the text tokens. Also: full record (rec_m), state restored after reading (*_rs) against the two-pass
reading without restoring (*_two), other-video full and 8-word records (other_m, o8_m*), and the 8-word record with extra tokens (s8).
"""
"""ovo_stream21.py (ovo-21): ovo_stream19.py reading saved records (--recload) plus
(1) state readings: *_rs = the record is forwarded first, then the 24 DeltaNet recurrent + conv states are restored to their pre-record values
    before the question (record visible only through the 8 full-attention layers' KV); *_so = the record is forwarded, its KV is removed and
    the state it produced is kept (record visible only through the DeltaNet state); rec_two = two-pass forward with nothing restored
    (must equal rec: check);
(2) record-part readings on the own record, +2K (no store entry dropped): notime (no time spans), tidx (time span + first 8 words per line),
    oldh / newh (earlier / later half of the record lines, split at half the tokens), shuf (line order shuffled, spans kept);
(3) --keep_ts 1 (NOT used in ovo-21: keeping them inside M took 6,149 of 8,192 entries in the smoke run): when a pending chunk is grouped, its non-visual tokens (timestamp text etc.) stay in the store, scored as the chunk's best
    group (they count against M).
"""
"""ovo_stream19.py (ovo-20): reading-only run (no writing) on saved records (--recload, mechanical record of ovo-18 / ovo-19), cut to the
question time (items ending <= k + 1 s). Readings: main; rec / rec_m (as before); hint / hint_m (cautionary header); old_m / old_hint_m (same
budget, the OLDEST store entries dropped instead of the lowest-score ones); other_m / other_hint_m / other_old_hint_m (previous video of this part,
its full saved record)."""
"""ovo_stream18o.py (ovo-19, OVO-Bench): ovo_stream18.py + --no_caps (skip the LVBench caption check), --no_hr (no offline high-res reading),
record files named with / -> __ (OVO video_rel has folders), keyframes decoded from the question file video path."""
"""ovo_stream18.py (ovo-18): ovo_stream17.py with (1) denser keyframes: --moments -1 = per event min(--kmax, max(4, ceil(len_s * --kpps)))
frame pairs (default one pair per 2 s, at most 16); (2) two records from the SAME level-0 event texts: record (multi rule: oldest run of 4
same-level items merged, as ovo-17) and record_sem (content merge: among items except the newest 4, the adjacent pair with the highest
cosine of their span-mean layer-23 visual features is merged by the same text-only call; feature = duration-weighted mean). Readings:
main; rec / rec_m; sem / sem_m; other / other_m / other_sem_m (previous video of this part); hr_m."""
"""ovo_stream17.py (ovo-17, full LVBench): ovo_stream15.py + --write 2 = in-stream keyframe record. At each event end found by the stream's
own boundary rule (ovo-14), --moments frame pairs (0.5 s apart, inside the event, already seen) are decoded at high resolution (700-768
visual tokens per pair, as lvb_kfrec.py) and the frozen model writes 2-3 sentences in a FRESH context (frames + current record + instruction;
no access to the stream cache; same prompt as lvb_kfrec.py); the record follows the multi rule (--recB tokens). Readings (sem_reads17):
main; rec / rec_m (own live record, +2K / same budget); other / other_m (record of the previous video of this part); hr_m (offline
high-res caption record, ovo-12). --write 0 --reads main: store A only (budget controls, e.g. --M 10240 / 16384)."""
"""ovo_stream15.py (ovo-15 readings): ovo_stream14.py run with --write 0 (no writing) and readings sem_reads15 (keyframe records).
"""
"""ovo_stream14.py (ovo-14): ovo_stream13r.py + in-stream writing of a bounded multi-scale record on the live store A cache (see the ovo-14 block
before run_video). Readings: main; ins / ins_m (own in-stream record, +2K / same budget); ins_other_m (previous video of this run); hr_m / old_m
(ovo-11 high-res / ovo-13 old-caption offline multi records, same budget). --write 0 runs main only (check that writing leaves the stream intact)."""
"""ovo_stream13r.py = ovo_stream13.py (ovo-12) + --reads (subset of readings) + --reccap (records must come from this caption folder). Used by ovo-13.
"""
"""ovo-12: ovo-11 bounded 2K semantic records read together with detail store A (stream identical to ovo_stream8 / ovo_stream6 store A).
Readings: main; rec_unifill / rec_multi / rec_notes / rec_multi_other (record text before the question, beyond the budget) and their _m
versions (lowest-score store entries dropped so that KV read + record text <= M); drop_only (same entries as rec_multi_m dropped, no text);
pyr_full / pyr_allcaps / pyr_full_other: full multi-scale hierarchy + all high-res captions / all captions only / other video's hierarchy (upper-bound references).
Everything below the first docstring line refers to ovo_stream8, from which this file is derived."""
"""Semantic readings in the mainstream streaming setting (full LVBench, frozen Qwen3.5-9B), on top of detail store A.
The stream is exactly ovo_stream6.py --cond store --score use (2 fps, 2-frame 1 s chunks, 98-112 visual tokens per chunk, per-layer budget M
incl. the template sink, recent window R, lazy grouping, store ranked by later-use). Only the answer-time readings differ.
Self-captions: memory_splice/results/lvb_cap (each 16 s span at 1 fps 320x240 described alone by the same model, <= 80 new tokens, no question).
At a question asked after chunk k, only captions whose span ends at or before k + 1 s are used.
Readings (all from one stream, one question at a time; KV, DeltaNet state and positions restored after each):
  main                 store A as streamed (flash attention) = ovo-03 reference
  sdpa_ref             same through torch SDPA with an explicit causal mask (reference for the boost readings)
  boost_tfidf3         ms-63: +log(alpha) on store entries whose 1 s chunk lies in the 3 caption spans with the highest TF-IDF to the question
  boost_rand3          same with 3 random caption spans (seeded per question)
  boost_time           ms-63: question states a time -> the caption span containing it and its two neighbours; else = boost_tfidf3
  boost_oracle         annotated evidence seconds (offline mechanism reference, not a method)
  cap_text             ms-56 reference: TF-IDF top-k captions ('From mm:ss to mm:ss: ...') as text before the question, beyond the budget
  cap_text_matched     same, the lowest-score store entries dropped so that store + recent + sink + caption text <= M
  cap_text_other       same retrieval over another video's captions (own timestamps, bodies of the other video)
  cap_text_rand        k random own captions, in time order
  cap_kv / cap_kv_other / cap_kv_matched   ms-56 read 1: separate text-only stream over the captions (own DeltaNet state, window WT text
                       tokens, evicted caption tokens kept by later-use up to ST), its KV appended in the visual answer pass
  fuse_text / fuse_text_other              ms-56 read 2: answer also inside the text stream, log-probs added to the visual ones
  text_alone / text_alone_other            text stream answering alone
  logcount             store A with +log(group size) on each representative's attention logits (counts without copies; vs sdpa_ref)
  fuse_text_matched    read 2 with nck + text-prefix store entries dropped from the visual pass (KV read <= M; plus the text stream's own DeltaNet state)
  cap_text_other uses the captions selected for cap_text (same spans and timestamps) with another video's bodies cut/extended to the same token length.
Caption text readings and the non-oracle boosts select from the archive of all visible captions (text, grows with video length); only cap_kv* is bounded.
"""
import os, sys, json, time, math, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--cond', required=True, choices=['full', 'window', 'random', 'store', 'deltas'])
ap.add_argument('--score', default='use', choices=['use', 'drift'], help='store ranking: later-use (ours) or chunk state drift (DeltaS)')
ap.add_argument('--buckets', type=int, default=0, help='equal time spans with equal quota when trimming (DeltaS uses 4); 0 = global ranking')
ap.add_argument('--M', type=int, default=8192)
ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--part', type=int, default=0)
ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--videos', default='', help='comma-separated video_rel list (smoke tests); overrides --part')
ap.add_argument('--redraw', type=int, default=0, help='random: redraw random scores of all store tokens at every trim (eviction re-randomised each step)')
ap.add_argument('--nogroup', type=int, default=0, help='1: store keeps single visual tokens (no within-chunk grouping), same ranking')
ap.add_argument('--vidfile', default='', help='file with one video_rel per line: restrict the part split to these videos (top-up runs)')
ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--nq', type=int, default=128)
ap.add_argument('--qfile', default='data/lvb_full_stream.jsonl', help='question file under ovo_bench/ (LVBench: lvb_full_stream 103 videos, or lvb_mcq76_stream 76 videos as in ovo-03)')
ap.add_argument('--prompt', default='ours', choices=['ours', 'official'])
ap.add_argument('--align', default='chunk', choices=['chunk', 'end'], help='chunk: chunk k (frames k, k+0.5 s) seen if k+1 <= t; end: seen if its last frame k+0.5 <= t')
ap.add_argument('--wt', type=int, default=2048, help='text stream window (text tokens)')
ap.add_argument('--st', type=int, default=2048, help='text stream caption store (text tokens)')
ap.add_argument('--ncap', type=int, default=12, help='captions retrieved as text')
ap.add_argument('--alpha', type=float, default=16.0, help='attention boost factor')
ap.add_argument('--capdir', default='lvb_cap', help='caption folder under memory_splice/results (lvb_cap: 320x240; lvb_cap_hr: ~720 tokens per frame pair)')
ap.add_argument('--reccap', default='lvb_cap_hr', help='caption folder the records must have been built from')
ap.add_argument('--write', type=int, default=1, help='1: write the in-stream record (ovo-14); 0: no writing (check run, main only)')
ap.add_argument('--insdir', default='lvb_ins/rec', help='folder under ovo_bench/results for the in-stream records')
ap.add_argument('--zthr', type=float, default=1.5); ap.add_argument('--minev', type=int, default=8); ap.add_argument('--maxev', type=int, default=60)
ap.add_argument('--recB', type=int, default=2048); ap.add_argument('--wmax', type=int, default=120)
ap.add_argument('--kfdir', default='lvb_kf/rec', help='ovo-15 keyframe record folder (2 moments)'); ap.add_argument('--kf4dir', default='lvb_kf4/rec', help='4-moment variant')
ap.add_argument('--reads', default='', help='comma list of readings to run (empty = all)')
ap.add_argument('--recdir', default='lvb_notes/rec', help='ovo-11 record folder under ovo_bench/results')
ap.add_argument('--moments', type=int, default=4); ap.add_argument('--kpps', type=float, default=0.5); ap.add_argument('--kmax', type=int, default=16); ap.add_argument('--klo', type=int, default=700); ap.add_argument('--khi', type=int, default=768)
ap.add_argument('--no_caps', type=int, default=0); ap.add_argument('--no_hr', type=int, default=0)
ap.add_argument('--recload', default='', help='saved record folder under results/ (ovo-20)')
ap.add_argument('--keep_ts', type=int, default=0, help='ovo-21: 1 = keep the non-visual (timestamp) tokens of grouped chunks in the store')
ap.add_argument('--skip_boost', type=int, default=0, help='1: skip sdpa_ref, logcount and boost readings (caption readings only)')
args = ap.parse_args()
assert args.cond == 'store' and args.score == 'use' and args.buckets == 0 and not args.nogroup, 'ovo_stream7 runs on store A only'
assert args.prompt == 'ours' or args.skip_boost, 'ask_text readings need the ours prompt; sem_reads17 readings (record before the question) work with the official OVO template'
OUT = os.path.abspath(args.out); OD = os.path.dirname(OUT); os.makedirs(OD, exist_ok=True)
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc3 import *          # model, proc, lm, LT, fwd, build_gpu, answer, maxpos, CAP, FULL, VTOK, LET, LETTERS, DEV, queries, apply_rotary_pos_emb
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
torch.manual_seed(args.seed)
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
Q = [json.loads(l) for l in open(f'{B}/{args.qfile}')]
byv = {}
for x in Q: byv.setdefault(x['video_rel'], []).append(x)
def nvis(t):
    if args.align == 'end': return max(1, int(math.floor(float(t) + 0.5 + 1e-6)))   # last frame of the last seen chunk is within 1 s before t
    return max(1, int(math.floor(float(t) + 1e-6)))       # chunk k covers [k, k+1) s; visible if k + 1 <= t (at least one chunk)
need = {v: max(nvis(x['realtime']) for x in qs) for v, qs in byv.items()}
for x in Q: assert LETTERS[x['gt']] == x['gt_letter'] and len(x['options']) <= len(LETTERS)
if args.videos:
    assert 'smoke' in OUT, 'smoke runs (--videos) must write under a smoke path'
    vids = args.videos.split(',')
else:
    if args.vidfile:
        keepv = set(l.strip() for l in open(args.vidfile) if l.strip()); need = {v: n for v, n in need.items() if v in keepv}
    order = sorted(need, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
    for v in order:
        j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
    vids = assign[args.part]
vids = sorted(vids, key=lambda v: (-need[v], v))   # longest first, so the previous video (donor) is at least as long
LIN = [i for i, t in enumerate(LT) if t != 'full_attention']
INF = 10 ** 9
gen = torch.Generator(device=DEV); gen.manual_seed(args.seed)
TXT0 = 'The following is a video stream, shown in time order.'

def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def group(X, tau=0.7):
    X = F.normalize(X.float(), dim=-1); S_ = (X @ X.T) > tau; free = torch.ones(len(X), dtype=torch.bool, device=DEV); out = []
    while free.any():
        i = int(free.nonzero()[0]); mem = free & S_[i]; mem[i] = True; out.append(mem.nonzero().squeeze(1)); free &= ~mem
    return out

def dims(w, h, lo=98, hi=112):
    """width, height (multiples of 32) with lo <= tokens <= hi per 2-frame chunk and aspect ratio closest to the source."""
    best = None
    for hh in range(1, 64):
        for ww in range(1, 64):
            if lo <= hh * ww <= hi:
                key = (abs(math.log((ww / hh) / (w / h))), -hh * ww)
                if best is None or key < best[0]: best = (key, hh, ww)
    return best[2] * 32, best[1] * 32

def build_cpu(v):
    qs = byv[v]; x0 = qs[0]; nC = need[v]; W_, H_ = dims(x0['w'], x0['h'])
    vr = VideoReader(x0['video'], ctx=dcpu(0), width=W_, height=H_); fps = vr.get_avg_fps(); n = len(vr)
    times = [k + d for k in range(nC) for d in (0.0, 0.5)]   # processor label = mean index / fps = k + 0.25 = midpoint of the two frames
    idx = [min(n - 1, int(round(t * fps))) for t in times]
    arr = np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0); del vr
    content = [{'type': 'text', 'text': TXT0}] + [{'type': 'video'}] * nC + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=2 * nC + 1, fps=2.0, frames_indices=[2 * k, 2 * k + 1], duration=(2 * nC + 1) / 2.0, video_backend='decord') for k in range(nC)]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[2 * k:2 * k + 2]) for k in range(nC)], video_metadata=metas, do_sample_frames=False,
                    size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16); del arr
    return dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=nC, T=2 * nC), (W_, H_)

BR = "\nQuestion: {}\nOptions:\n{}\n\nRespond only with the letter corresponding to your chosen option (e.g., A, B, C). \nDo not include any additional text or explanation in your response.\n"   # OVO-Bench constant.py BR_PROMPT_TEMPLATE
def qofficial(x): return BR.format(x['question'], '; '.join(f'{chr(65 + i)}. {o}' for i, o in enumerate(x['options'])) + ';')
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
def lin_states(c): return {i: (c.layers[i].recurrent_states.clone(), c.layers[i].conv_states.clone()) for i in LIN}
def set_lin(c, st):
    for i, (r, cv) in st.items(): c.layers[i].recurrent_states = r.clone(); c.layers[i].conv_states = cv.clone()
def kv_of(c): return {li: (c.layers[li].keys, c.layers[li].values) for li in FULL}
def set_kv(c, kv):
    for li, (k, v) in kv.items(): c.layers[li].keys = k; c.layers[li].values = v

def ask(S, c, mp, x, kv=None, zero_state=False, notes='', sdpa=False, bias=None, mask=None):
    """score one question on cache c (optionally with temporary per-layer KV, zeroed DeltaNet state, caption notes before the question,
    or the SDPA path with an additive bias on the cached keys); cache restored afterwards."""
    st = lin_states(c); orig = kv_of(c)
    if kv is not None: set_kv(c, kv)
    if zero_state:
        for i in LIN:
            c.layers[i].recurrent_states = torch.zeros_like(c.layers[i].recurrent_states); c.layers[i].conv_states = torch.zeros_like(c.layers[i].conv_states)
    if bias is not None: assert sdpa and len(bias) == c.layers[FULL[0]].keys.shape[2], (len(bias), c.layers[FULL[0]].keys.shape[2])
    BST.update(on=sdpa, bias=bias, calls=0, mask=mask if sdpa else None, mass={})
    try:
        if args.prompt == 'ours': lg = answer(S, c, mp, notes + qtext(x))[0][:len(x['options'])].float().cpu()
        else:
            sid = torch.tensor(proc.tokenizer.encode(notes + qofficial(x) + S['post'], add_special_tokens=False), device=DEV)
            e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
            h = lm(inputs_embeds=e, position_ids=p, past_key_values=c, use_cache=True).last_hidden_state[:, -1]; g = model.lm_head(h)[0].float()
            lg = torch.stack([torch.logsumexp(g[LET[L]], 0) for L in LETTERS])[:len(x['options'])].cpu()
        if sdpa: assert BST['calls'] == len(FULL), BST['calls']
    finally:
        BST.update(on=False, bias=None, mask=None)
        set_kv(c, orig); set_lin(c, st)
    return lg

def rerope(K, p_from, p_to):
    """K (1, h, n, d) already rotated at 3-D positions p_from (3, n); rotate to p_to (3, n). RoPE angle is linear in position per dim."""
    delta = (p_to - p_from).view(3, 1, -1)
    cos, sin = lm.rotary_emb(torch.zeros(1, K.shape[2], 1, device=K.device, dtype=torch.float32), delta)
    _, Kn = apply_rotary_pos_emb(K.float(), K.float(), cos, sin)
    return Kn.to(K.dtype)
def rot(K, p):
    cos, sin = lm.rotary_emb(torch.zeros(1, K.shape[2], 1, device=K.device, dtype=torch.float32), p.view(3, 1, -1))
    return apply_rotary_pos_emb(K.float(), K.float(), cos, sin)[1]

with torch.no_grad():   # self-test: re-rotation is invertible and identity at zero shift
    _K = torch.randn(1, 4, 50, 256, device=DEV, dtype=torch.bfloat16); _p = torch.randint(0, 5000, (3, 50), device=DEV); _q = torch.randint(0, 5000, (3, 50), device=DEV)
    _e0 = float((rerope(_K, _p, _p) - _K).abs().max()); _e1 = float((rerope(rerope(_K.float(), _p, _q), _q, _p) - _K.float()).abs().max())
    _e2 = float((rerope(rot(_K.float(), _p), _p, _q) - rot(_K.float(), _q)).abs().max())
    print('rerope self-test: identity %.2e, round-trip %.2e, direct %.2e' % (_e0, _e1, _e2), flush=True); assert _e0 < 1e-2 and _e1 < 5e-2 and _e2 < 5e-2

# ---------------- semantic readings: captions, text stream (ms-56), attention boost (ms-63) ----------------
import re, collections, zlib, copy
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward as _sdpa
CAPD = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/' + args.capdir
ALLV = sorted(u for u in {json.loads(l)['video_rel'] for l in open(f'{B}/data/lvb_full_stream.jsonl')} if os.path.exists(f'{CAPD}/{u}.json'))   # other-video mapping over all 103 LVBench videos
for _v in ([] if args.no_caps else vids): assert os.path.exists(f'{CAPD}/{_v}.json'), ('missing captions', _v)
print('videos with captions', len(ALLV), 'of 103', flush=True)
assert args.no_caps or set(vids) <= set(ALLV), 'videos without captions'
assert not any('\n(A)' in x['question'] for x in Q), 'question field must hold the stem only'
n_ev = sum(x.get('ev_a') is not None and x.get('ev_b') is not None for x in Q); print('questions with evidence', n_ev, 'of', len(Q), flush=True)
if 'smoke' not in OUT and not args.no_caps: assert n_ev > 0, 'no ev_a/ev_b in qfile'
if 'smoke' not in OUT: assert len(ALLV) == 103, 'all 103 videos need captions for the other-video mapping'
CAPS = {_v: json.load(open(f'{CAPD}/{_v}.json')) for _v in ALLV}
def other_of(v):   # ms-56 rule: next video (sorted) with at least as many caption spans; else the one with most spans
    i = ALLV.index(v); n = len(CAPS[v]['captions'])
    for j in range(1, len(ALLV)):
        u = ALLV[(i + j) % len(ALLV)]
        if len(CAPS[u]['captions']) >= n: return u
    return max((u for u in ALLV if u != v), key=lambda u: len(CAPS[u]['captions']))
OTHER = {v: other_of(v) for v in ALLV}
def visible_caps(v, k):
    """captions whose 16 s span ends at or before the end of chunk k (k + 1 s)"""
    C = CAPS[v]; n = sum(1 for (a, b) in C['chunk_times'] if b <= k + 1 + 1e-6)
    return dict(chunk_times=[tuple(t) for t in C['chunk_times'][:n]], captions=C['captions'][:n])
def other_caps(v, Cv):
    """another video's caption bodies on this video's spans (cycled if shorter), own timestamps"""
    Co = CAPS[OTHER[v]]['captions']; return dict(chunk_times=Cv['chunk_times'], captions=[Co[j % len(Co)] for j in range(len(Cv['captions']))])
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
def tf_scores(texts, q):   # ms-56 / ms-63 TF-IDF
    tok = lambda s: re.findall(r'[a-z0-9]+', s.lower()); docs = [collections.Counter(tok(t)) for t in texts]; N = len(docs)
    df = collections.Counter(w for d_ in docs for w in d_); qw = set(tok(q))
    return np.array([sum((d_[w] / max(1, sum(d_.values()))) * math.log((N + 1) / (df[w] + 0.5)) for w in qw if w in d_) for d_ in docs], float)
def tfidf_top(texts, q, k): return sorted(np.argsort(tf_scores(texts, q))[::-1][:k].tolist())
def qtime(q):   # ms-63: first stated time range -> midpoint, single time -> itself
    ts = []
    for m in re.finditer(r'\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b', q.split('\n(A)')[0]):
        h, mi, s = m.groups(); ts.append(int(h) * 3600 + int(mi) * 60 + int(s) if s else int(h) * 60 + int(mi))
    if not ts: return None
    return (ts[0] + ts[1]) / 2 if len(ts) >= 2 else ts[0]
tmpl_t = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': 'Notes written while watching a long video, in time order:@@Q@@'}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
TPRE, TPOST = tmpl_t.split('@@Q@@')
def catkv(a, b):
    if a is None: return b
    if b is None: return a
    return [(torch.cat([x[0], y[0]], 2), torch.cat([x[1], y[1]], 2)) for x, y in zip(a, b)]
def cap_tokens(C, Cother=None):   # ms-56: timestamp prefix + body; other-video body cut/extended to the own length
    out = []
    for k in range(len(C['captions'])):
        a_, b_ = C['chunk_times'][k]; pre = proc.tokenizer.encode(f'\nFrom {mmss(a_)} to {mmss(b_)}: ', add_special_tokens=False)
        mine = proc.tokenizer.encode(C['captions'][k].strip(), add_special_tokens=False)
        if Cother is None: body = mine
        else:
            body = []; j = k
            while len(body) < len(mine):
                body += proc.tokenizer.encode(Cother['captions'][j % len(Cother['captions'])].strip() + ' ', add_special_tokens=False); j += 1
            body = body[:len(mine)]
        out.append(pre + body)
    return out
def tprune(store):
    if not store: return store
    sc = torch.cat([s[0] for s in store])
    if len(sc) <= args.st: return store
    keep = torch.zeros(len(sc), dtype=torch.bool); keep[sc.topk(args.st).indices] = True; out = []; o = 0
    for u, kv in store:
        m = keep[o:o + len(u)]; o += len(u)
        if m.any(): out.append((u[m], [(K[:, m], V[:, m]) for K, V in kv]))
    return out
def text_stream(C, Cother=None, mp=None):
    """ms-56 text stream. returns (text cache with window, caption KV = store + window per FULL layer, store KV, last position, tokens written)"""
    ids0 = torch.tensor(proc.tokenizer.encode(TPRE, add_special_tokens=False), device=DEV); TOK = cap_tokens(C, Cother)
    base = 0 if mp is None else max(0, mp - len(ids0) - sum(len(t) for t in TOK))   # captions end right before the visual question position
    p0 = (base + torch.arange(len(ids0), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    cache = lm(inputs_embeds=model.get_input_embeddings()(ids0[None]), position_ids=p0, use_cache=True).past_key_values; P = len(ids0); pos = base + P; win = []; use = {}; store = []; ntok = 0
    for k in range(len(TOK)):
        ids = torch.tensor(TOK[k], device=DEV); n = len(ids); p = (pos + torch.arange(n, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        CAP['on'] = True; CAP['H'] = {}; cache = lm(inputs_embeds=model.get_input_embeddings()(ids[None]), position_ids=p, past_key_values=cache, use_cache=True).past_key_values; CAP['on'] = False; H = CAP['H']
        assert len(H) > 0
        pos += n; ntok += n; win.append((k, n)); off = P; pos_in = {}
        for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
        for kk in pos_in:
            if kk == k: continue
            o0, o1 = pos_in[kk]; tot = 0
            for li in FULL: tot = tot + att(queries(H, li, p, n=min(128, n)), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
            use[kk] = use.get(kk, 0) + tot
        keep = keep_recent(win, args.wt)
        if len(keep) < len(win):
            for kk, nn_ in win:
                if kk in {x for x, _ in keep}: continue
                o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV))
                store.append((u.float().cpu(), [(cache.layers[li].keys[0, :, o0:o1].half().cpu(), cache.layers[li].values[0, :, o0:o1].half().cpu()) for li in FULL]))
                if sum(len(s[0]) for s in store) > 2 * args.st: store = tprune(store)
            apply_keep(cache, win, keep, P); win = keep
    store = tprune(store)
    mem = None if not store else [(torch.cat([s[1][j][0] for s in store], 1)[None].to(DEV, torch.bfloat16), torch.cat([s[1][j][1] for s in store], 1)[None].to(DEV, torch.bfloat16)) for j in range(len(FULL))]
    win_kv = [(cache.layers[li].keys[:, :, P:].clone(), cache.layers[li].values[:, :, P:].clone()) for li in FULL]
    return cache, catkv(mem, win_kv), mem, pos - 1, ntok
def tsnap(cache): return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
def trestore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
def ask_text(cache, mem, mp, q):
    """ms-56 read 2: answer inside the text stream (its window is in the cache; its store prepended)"""
    st = tsnap(cache); n = set_mem(cache, mem) if mem is not None else 0
    lg = answer({'post': TPOST}, cache, mp, q)[0]
    for li in FULL:
        L_ = cache.layers[li]; L_.keys = L_.keys[:, :, n:]; L_.values = L_.values[:, :, n:]
    trestore(cache, st); return lg
# attention boost (ms-63 / lvb_boost3): bias on cached keys through torch SDPA with an explicit bottom-right causal mask
BST = {'on': False, 'bias': None, 'calls': 0, 'mask': None, 'mass': {}}
_oatt = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn_boost(module, query, key, value, attention_mask, **kw):
    if BST['on'] and module.layer_idx in FULL:
        nq, nk = query.shape[2], key.shape[2]
        i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
        m = torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > (nk - nq) + i, float('-inf'))
        b = BST['bias']
        if b is not None:
            bb = torch.zeros(nk, dtype=query.dtype, device=query.device); bb[:len(b)] = b.to(query.dtype); m = m + bb[None, :]
        BST['calls'] += 1; sc_ = kw.get('scaling', getattr(module, 'scaling', None))
        if BST['mask'] is not None:   # attention share of the last query (mean over heads, mean over FULL layers) on the boosted entries
            ql = query[:, :, -1:].float(); Kr = key.float().repeat_interleave(query.shape[1] // key.shape[1], 1)
            a = ((ql @ Kr.transpose(-1, -2)) * sc_ + m[-1:].float()).softmax(-1)[0, :, 0].mean(0)
            for nm, mk in BST['mask'].items(): BST['mass'][nm] = BST['mass'].get(nm, 0.0) + float(a[:len(mk)][mk.to(a.device)].sum()) / len(FULL)
        return _sdpa(module, query, key, value, m[None, None], dropout=0.0, scaling=sc_, is_causal=False)
    return _oatt(module, query, key, value, attention_mask, **kw)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn_boost

NOTE_HEAD = 'Notes written while watching earlier parts of the video:\n'
NTP = len(proc.tokenizer.encode(TPRE, add_special_tokens=False))   # text-stream template prefix, read by text_alone / fuse_*
SEM_NAMES = ['sdpa_ref', 'logcount', 'boost_tfidf3', 'boost_rand3', 'boost_time', 'cap_text', 'cap_text_matched', 'cap_text_other', 'cap_text_rand',
             'cap_kv', 'cap_kv_other', 'cap_kv_matched', 'text_alone', 'text_alone_other', 'fuse_text', 'fuse_text_other', 'fuse_text_matched']
REC_NAMES = ['rec_unifill', 'rec_unifill_m', 'rec_multi', 'rec_multi_m', 'rec_notes', 'rec_notes_m', 'rec_multi_other', 'rec_multi_other_m', 'drop_only', 'pyr_full', 'pyr_allcaps', 'pyr_full_other']
RECD = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/' + args.recdir
def load_rec(v):
    R_ = json.load(open(f'{RECD}/{v}.json')); assert R_['max_caps'] == 0 and R_['B'] == 2048, (v, R_['max_caps'], R_['B']); assert R_.get('capdir', 'lvb_cap_hr') == args.reccap, (v, R_.get('capdir')); return R_

# ---- full multi-scale hierarchy (upper-bound reference, beyond the budget): replay ovo-11's multi rule with its logged merge outputs to
#      recover every merged item's span, then list all levels (coarse to fine) plus every 16-s high-res caption
CAPHR = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/lvb_cap_hr'
_QF = [json.loads(l) for l in open(f'{B}/data/lvb_full_stream.jsonl')]; QT11 = {}
for _x in _QF: QT11[_x['video_rel']] = min(QT11.get(_x['video_rel'], 1e18), float(_x['realtime']))
def _ntok(s_): return len(proc.tokenizer.encode(s_, add_special_tokens=False))
def _line(a_, b_, t_): return f'From {mmss(a_)} to {mmss(b_)}: {t_.strip()}'
PYR = {}
def load_pyr(v):
    if v in PYR: return PYR[v]
    R_ = load_rec(v); C_ = json.load(open(f'{CAPHR}/{v}.json'))
    caps = [(tuple(ab), t_) for ab, t_ in zip(C_['chunk_times'], C_['captions']) if ab[1] <= QT11[v] + 1e-6]
    logs = [d for d in R_['log_multi'] if d['op'] == 'merge']; items = []; merged = []; k_ = 0; m_ = 0
    def text(): return '\n'.join(_line(a_, b_, t_) for (a_, b_, t_, _) in items)
    def run(lim):
        for i in range(0, lim - 4 + 1):
            if all(items[j][3] == items[i][3] for j in range(i, i + 4)): return i
        return None
    while True:
        if _ntok(text()) > R_['B']:
            i = run(len(items) - 4)
            if i is None: i = run(len(items))
            if i is None: items.pop(0); continue
            g = items[i:i + 4]; out = logs[m_]['out']; assert logs[m_]['level'] == g[0][3] + 1; m_ += 1
            it = (g[0][0], g[-1][1], out, g[0][3] + 1); items[i:i + 4] = [it]; merged.append(it); continue
        if k_ >= len(caps): break
        (a_, b_), t_ = caps[k_]; items.append((a_, b_, t_, 0)); k_ += 1
    assert m_ == len(logs) and text() == R_['multi'], ('replay mismatch', v, m_, len(logs))
    L = max([it[3] for it in merged], default=0); parts = ['Summaries at several time scales (coarse to fine), then every 16-second description.']
    for lv in range(L, 0, -1):
        rows_ = sorted([it for it in merged if it[3] == lv])
        parts.append(f'Level {lv} summaries (about {16 * 4 ** lv // 60} min each):'); parts += [_line(a_, b_, t_) for (a_, b_, t_, _) in rows_]
    parts.append('16-second descriptions:'); parts += [_line(a_, b_, t_) for (a_, b_), t_ in caps]
    allc = '\n'.join(_line(a_, b_, t_) for (a_, b_), t_ in caps)
    PYR[v] = ('\n'.join(parts), allc, R_['dur'], len(merged), L)
    return PYR[v]

def sem_reads(S, cache, mp, x, v, k, base, kind, chk, score, cnt, st_i, nst, full_tok, TS):
    """ovo-12 readings for one question: ovo-11 bounded 2K records (built online from high-res captions, question-agnostic) as text
    before the question, on top of store A; '_m' = the lowest-score store entries dropped so that all KV read + record text <= M."""
    res = []; nall = len(kind)
    def put(name, lg, n_read, **extra):
        pred = int(lg.argmax()); r = dict(base, reading=name, logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'], correct=int(pred == x['gt']), n_read=int(n_read), **extra)
        r['retention'] = round(r['n_read'] / full_tok, 4); res.append(r)
    lg_main = ask(S, cache, mp, x); put('main', lg_main, nall, n_store=nst)
    qq = qtext(x)
    def ntext(nt): return len(proc.tokenizer.encode('\n' + nt + qq, add_special_tokens=False)) - len(proc.tokenizer.encode('\n' + qq, add_special_tokens=False))
    def drop_lowest(n):   # KV without the n lowest-score store entries (time order kept); same rule as ovo_stream8 cap_text_matched
        o = st_i[score[st_i].argsort()]; drop = o[:min(n, len(o))]; keepm = torch.ones(nall, dtype=torch.bool, device=DEV); keepm[drop] = False
        ki = keepm.nonzero().squeeze(1)
        return {li: (cache.layers[li].keys[:, :, ki], cache.layers[li].values[:, :, ki]) for li in FULL}, len(ki), len(drop)
    R_ = load_rec(v); Ro = load_rec(OTHER[v]); assert OTHER[v] != v
    assert R_['dur'] <= float(x['realtime']) + 1e-6, ('record uses captions after the question', v, R_['dur'], x['realtime'])
    common = dict(other_video=OTHER[v], rec_dur=R_['dur'])
    n_multi = None
    RD_ = set(args.reads.split(',')) if args.reads else None
    def want(nm): return RD_ is None or nm in RD_
    for name, txt in [('rec_unifill', R_['unifill']), ('rec_multi', R_['multi']), ('rec_notes', R_['notes']), ('rec_multi_other', Ro['multi'])]:
        if not (want(name) or want(name + '_m')): continue
        notes = NOTE_HEAD + txt + '\n'; n_txt = ntext(notes)
        if name == 'rec_multi': n_multi = n_txt
        if want(name): put(name, ask(S, cache, mp, x, notes=notes), nall + n_txt, n_text=n_txt, **common)
        if want(name + '_m'):
            kvm, nk, nd = drop_lowest(n_txt); assert nk + n_txt <= args.M, (nk, n_txt)
            put(name + '_m', ask(S, cache, mp, x, kv=kvm, notes=notes), nk + n_txt, n_text=n_txt, n_dropped=nd, **common); del kvm
    if not want('drop_only'): return res
    kvm, nk, nd = drop_lowest(n_multi)   # control: the same store entries removed as in rec_multi_m, no text
    put('drop_only', ask(S, cache, mp, x, kv=kvm), nk, n_dropped=nd, **common); del kvm
    if RD_ is not None and not want('pyr_full'): return res
    # ---- upper-bound references (beyond the budget): full hierarchy, all 16-s captions, other video's full hierarchy
    pyr, allc, pdur, nmerged, ltop = load_pyr(v); assert pdur <= float(x['realtime']) + 1e-6
    for name, txt in [('pyr_full', pyr), ('pyr_allcaps', allc)]:
        notes = NOTE_HEAD + txt + '\n'; n_txt = ntext(notes)
        put(name, ask(S, cache, mp, x, notes=notes), nall + n_txt, n_text=n_txt, n_merged=nmerged, top_level=ltop, **common)
    pyr_o = load_pyr(OTHER[v])[0]
    notes = NOTE_HEAD + pyr_o + '\n'; n_txt = ntext(notes)
    put('pyr_full_other', ask(S, cache, mp, x, notes=notes), nall + n_txt, n_text=n_txt, **common)
    return res



def rows(reading):
    out = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try: r = json.loads(l)
            except Exception: continue          # truncated last line after a kill
            if r.get('kind') == 'q' and r['reading'] == reading: out.add(r['id'])
    return out
DONE = rows('main'); fo = open(OUT, 'a')
if os.path.exists(OUT) and os.path.getsize(OUT):
    with open(OUT, 'rb') as f_: f_.seek(-1, 2); last_ = f_.read(1)
    if last_ != b'\n': fo.write('\n'); fo.flush()   # a killed run left a truncated last line
DON = f'{OD}/donor_{os.path.basename(OUT)}'
pass   # no donor directory in ovo_stream7
def w(r): fo.write(json.dumps(r) + '\n'); fo.flush()
def wall(rs): fo.write(''.join(json.dumps(r) + '\n' for r in rs)); fo.flush()   # one write per question, 'main' last

def select(si, ch, sc, cap):
    """boolean mask over candidates si: keep cap entries. buckets=0: global top score. buckets=N (DeltaS 3.3): N equal time spans of the
    candidates' chunk arrival times, equal quota each, highest score first; unused quota filled by the highest remaining scores."""
    keepm = torch.zeros(len(si), dtype=torch.bool, device=DEV)
    if args.buckets <= 0:
        keepm[sc.argsort(descending=True)[:cap]] = True; return keepm
    t0, t1 = float(ch.min()), float(ch.max()) + 1.0; edges = torch.linspace(t0, t1, args.buckets + 1, device=DEV)
    b = torch.bucketize(ch.float(), edges[1:-1], right=True); q = cap // args.buckets
    for j in range(args.buckets):
        ix = (b == j).nonzero().squeeze(1)
        if len(ix): keepm[ix[sc[ix].argsort(descending=True)[:q]]] = True
    left = cap - int(keepm.sum())
    if left > 0:
        rest = (~keepm).nonzero().squeeze(1); keepm[rest[sc[rest].argsort(descending=True)[:left]]] = True
    return keepm


# ======== ovo-14: in-stream writing of a bounded multi-scale record on the live store A cache ========
# At an event boundary (layer-23 visual mean of chunk k drops in cosine to chunk k-1 by more than --zthr running SDs; event >= --minev s)
# or when an event reaches --maxev s, or just before questions (flush), the frozen model writes 2-3 sentences about the event with the
# current record in the prompt, by greedy decoding on top of the live cache; KV references and DeltaNet states are restored afterwards
# (same mechanism as ask()), the later-use capture (CAP) is off, and the global RNG is forked. The record follows ovo-11's multi rule:
# each event text is a level-0 item; while over --recB tokens, the oldest run of 4 same-level items (newest 4 protected) is merged by a
# text-only call into one item of the next level.
TOK = proc.tokenizer
EOSW = sorted({TOK.convert_tokens_to_ids('<|im_end|>'), 248044} - {None})
EMB = model.get_input_embeddings()
def ntok_(s_): return len(TOK.encode(s_, add_special_tokens=False))
def line_(a_, b_, t_): return f'From {mmss(a_)} to {mmss(b_)}: {t_.strip()}'
WPROMPT = ('Notes written while watching earlier parts of the video:\n{notes}\n\nDescribe what happens in the video from {a} to {b} (the part just '
           'watched) in 2-3 sentences. Mention the people, objects, actions, the setting, and any visible text or numbers. If a person or object '
           'from the notes or from earlier in the video appears again, say so. Be factual and specific.')
MERGE_P = ('Below are consecutive notes about a long video, in time order. Merge them into ONE note of at most 50 words that covers '
           'the whole span. Keep names, on-screen text, numbers and the order of events. Write only the merged note.\n\n')
@torch.no_grad()
def write_gen(S, c, mp, text, nmax):
    assert not CAP['on']
    st = lin_states(c); orig = kv_of(c); gen = []
    try:
        sid = TOK.encode('\n' + text + S['post'], add_special_tokens=False)
        e = EMB(torch.tensor([sid], device=DEV)); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        h = lm(inputs_embeds=e, position_ids=p, past_key_values=c, use_cache=True).last_hidden_state[:, -1]
        nxt = int(model.lm_head(h)[0].argmax()); pos_ = mp + 1 + len(sid)
        for _ in range(nmax):
            if nxt in EOSW: break
            gen.append(nxt)
            e = EMB(torch.tensor([[nxt]], device=DEV)); p = torch.full((3, 1, 1), pos_, device=DEV, dtype=torch.long); pos_ += 1
            h = lm(inputs_embeds=e, position_ids=p, past_key_values=c, use_cache=True).last_hidden_state[:, -1]
            nxt = int(model.lm_head(h)[0].argmax())
        hit = len(gen) == nmax
    finally:
        set_kv(c, orig); set_lin(c, st)
    return TOK.decode(gen, skip_special_tokens=True).strip(), len(sid), len(gen), hit
@torch.no_grad()
def gen_text(prompt, nmax=100):
    t_ = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids_ = TOK(t_, return_tensors='pt', add_special_tokens=False).input_ids.to(DEV)
    g = model.generate(input_ids=ids_, attention_mask=torch.ones_like(ids_), max_new_tokens=nmax, do_sample=False, eos_token_id=EOSW, pad_token_id=TOK.pad_token_id)
    return TOK.decode(g[0, ids_.shape[1]:], skip_special_tokens=True).strip()
def orun(items, protect):
    lim = len(items) - protect
    for i in range(0, lim - 3):
        if all(items[j][3] == items[i][3] for j in range(i, i + 4)): return i
    return None
class InRec:
    def __init__(s):
        s.items = []; s.e0 = 0; s.prevf = None; s.n = 0; s.mu = 0.0; s.m2 = 0.0; s.events = []; s.wt = 0.0; s.mt = 0.0; s.nmerge = 0
        s.hits = 0; s.dt = 0.0; s.vtok = 0; s.npairs = 0; s.ptok = 0; s.gtok = 0; s.nb = {'boundary': 0, 'max': 0, 'flush': 0}; s.cos = []
    def text(s): return '\n'.join(line_(a_, b_, t_) for (a_, b_, t_, _) in s.items)
    def boundary(s, f, k):
        """True if chunk k starts a new event: cosine(chunk k, chunk k-1) more than zthr running SDs below its running mean."""
        if s.prevf is None: s.prevf = f; return False
        cs = float(F.cosine_similarity(f, s.prevf, 0)); s.prevf = f; z = None
        s.cos.append(round(cs, 5))
        if s.n >= 10: z = (cs - s.mu) / max(math.sqrt(s.m2 / (s.n - 1)), 1e-6)
        s.n += 1; d = cs - s.mu; s.mu += d / s.n; s.m2 += d * (cs - s.mu)
        return z is not None and z < -args.zthr and k - s.e0 >= args.minev
    def add(s, a_, b_, t_):
        s.items.append((a_, b_, t_, 0))
        while ntok_(s.text()) > args.recB:
            i = orun(s.items, 4)
            if i is None: i = orun(s.items, 0)
            if i is None: s.items.pop(0); continue
            g = s.items[i:i + 4]; t1 = time.time()
            out = gen_text(MERGE_P + '\n'.join(line_(a, b, t) for (a, b, t, _) in g)); s.mt += time.time() - t1; s.nmerge += 1
            s.items[i:i + 4] = [(g[0][0], g[-1][1], out, g[0][3] + 1)]

class SemRec(InRec):
    # ovo-18 content merge: adjacent pair (outside the newest 4) with the most similar span-mean visual feature
    def __init__(s): super().__init__(); s.Fe = []
    def add(s, a_, b_, t_, f):
        assert f is not None
        s.items.append((a_, b_, t_, 0)); s.Fe.append((f, float(b_ - a_)))
        while ntok_(s.text()) > args.recB:
            lim = len(s.items) - 4
            if lim < 2: s.items.pop(0); s.Fe.pop(0); continue
            sims = [float(F.cosine_similarity(s.Fe[i][0], s.Fe[i + 1][0], 0)) for i in range(lim - 1)]
            i = int(np.argmax(sims)); g = s.items[i:i + 2]; t1 = time.time()
            out = gen_text(MERGE_P + '\n'.join(line_(a, b, t) for (a, b, t, _) in g)); s.mt += time.time() - t1; s.nmerge += 1
            (f1, w1), (f2, w2) = s.Fe[i], s.Fe[i + 1]
            s.items[i:i + 2] = [(g[0][0], g[-1][1], out, max(g[0][3], g[1][3]) + 1)]; s.Fe[i:i + 2] = [((f1 * w1 + f2 * w2) / (w1 + w2), w1 + w2)]
RUN = {'ir': None}
def RP(v_): return v_.replace('/', '__')
def save_rec(v, IR, t0, nC):
    json.dump(dict(video=v, record=IR.text(), record_sem=RUN['ir2'].text(), levels_sem=[it[3] for it in RUN['ir2'].items], n_merge_sem=RUN['ir2'].nmerge, merge_sem_s=round(RUN['ir2'].mt, 1), record_sem_tok=ntok_(RUN['ir2'].text()), kpps=args.kpps, kmax=args.kmax, n_pairs=IR.npairs, levels=[it[3] for it in IR.items], events=IR.events, n_events=len(IR.events), triggers=IR.nb,
                   n_merge=IR.nmerge, write_s=round(IR.wt, 1), merge_s=round(IR.mt, 1), total_s=round(time.time() - t0, 1), video_s=nC,
                   write_prompt_tok=IR.ptok, write_gen_tok=IR.gtok, write_hit_limit=IR.hits, record_tok=ntok_(IR.text()),
                   mode=args.write, moments=args.moments, decode_s=round(IR.dt, 1), write_video_tok=IR.vtok, zthr=args.zthr, minev=args.minev, maxev=args.maxev, recB=args.recB, wmax=args.wmax, cos=IR.cos), open(f'{INSD}/{RP(v)}.json.tmp', 'w'))
    os.replace(f'{INSD}/{RP(v)}.json.tmp', f'{INSD}/{RP(v)}.json')
INSD = os.path.join(B, 'results', args.insdir); os.makedirs(INSD, exist_ok=True)

# ======== ovo-17: keyframe writer (fresh context; identical prompt and decoding to lvb_kfrec.py) ========
KWP = ('Notes written while watching earlier parts of the video:\n{notes}\n\nThe frames above are from {a} to {b} of the video (the part just watched). '
       'Describe what happens in this part in 2-3 sentences. Mention the people, objects, actions, the setting, and any visible text or numbers. '
       'If a person or object from the notes appears again, say so. Be factual and specific.')
def kdims(w, h, lo, hi):   # same as lvb_kfrec.py / lvb_cap_hr.py
    best = None
    for hh in range(1, 80):
        for ww in range(1, 80):
            if lo <= hh * ww <= hi:
                key = (abs(math.log((ww / hh) / (w / h))), -hh * ww)
                if best is None or key < best[0]: best = (key, hh, ww)
    return best[2] * 32, best[1] * 32
@torch.no_grad()
def kf_write(frames, a, b, notes):
    assert not CAP['on'] and not BST['on']
    txt = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': KWP.format(notes=notes, a=mmss(a), b=mmss(b))}]}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    K_ = len(frames); meta = VideoMetadata(total_num_frames=K_, fps=K_ / max(1e-6, b - a), frames_indices=list(range(K_)), duration=float(b - a), video_backend='decord')
    inp = proc(text=[txt], videos=[np.ascontiguousarray(frames)], video_metadata=[meta], do_sample_frames=False,
               size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    inp = {k_: (v_.to(DEV) if hasattr(v_, 'to') else v_) for k_, v_ in dict(inp).items()}; inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    nvt = int((inp['input_ids'] == model.config.video_token_id).sum()); L_ = inp['input_ids'].shape[1]
    g = model.generate(**inp, max_new_tokens=args.wmax, do_sample=False, eos_token_id=EOSW, pad_token_id=TOK.pad_token_id)[0, L_:].tolist()
    cut = next((i for i, t in enumerate(g) if t in EOSW), None); gids = g[:cut] if cut is not None else g
    return TOK.decode(g, skip_special_tokens=True).strip(), L_, nvt, len(gids), cut is None
VRH = {}
HRD = os.path.join(B, 'results', 'lvb_notes', 'rec'); OLDD = os.path.join(B, 'results', 'lvb_notes_old', 'rec')
def sem_reads14(S, cache, mp, x, v, k, base, kind, chk, score, cnt, st_i, nst, full_tok, TS):
    res = []; nall = len(kind)
    def put(name, lg, n_read, **extra):
        pred = int(lg.argmax()); r = dict(base, reading=name, logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'], correct=int(pred == x['gt']), n_read=int(n_read), **extra)
        r['retention'] = round(r['n_read'] / full_tok, 4); res.append(r)
    lg_main = ask(S, cache, mp, x); put('main', lg_main, nall, n_store=nst)
    if not args.write: return res
    qq = qtext(x)
    def ntext(nt): return len(proc.tokenizer.encode('\n' + nt + qq, add_special_tokens=False)) - len(proc.tokenizer.encode('\n' + qq, add_special_tokens=False))
    def drop_lowest(n):
        o = st_i[score[st_i].argsort()]; drop = o[:min(n, len(o))]; keepm = torch.ones(nall, dtype=torch.bool, device=DEV); keepm[drop] = False
        ki = keepm.nonzero().squeeze(1)
        return {li: (cache.layers[li].keys[:, :, ki], cache.layers[li].values[:, :, ki]) for li in FULL}, len(ki), len(drop)
    IR = RUN['ir']; texts = [('ins', IR.text(), v)]
    iv = vids.index(v)
    if iv > 0:   # previous video of this part (first video of a part has no content placebo)
        f_ = f'{INSD}/{vids[iv - 1]}.json'; assert os.path.exists(f_), ('missing other-video record', f_)
        Ro_ = json.load(open(f_)); assert Ro_['video'] != v and Ro_['wmax'] == args.wmax and Ro_['zthr'] == args.zthr; texts.append(('ins_other', Ro_['record'], vids[iv - 1]))
    for nm, dirr, cap_ in (('hr', HRD, 'lvb_cap_hr'), ('old', OLDD, 'lvb_cap')):
        f_ = f'{dirr}/{v}.json'; assert os.path.exists(f_), ('missing offline record', f_)
        R_ = json.load(open(f_)); assert R_['max_caps'] == 0 and R_['B'] == 2048 and R_.get('capdir', 'lvb_cap_hr') == cap_, (f_, R_.get('capdir'))
        texts.append((nm, R_['multi'], v))
    common = dict(n_events=len(IR.events), ins_levels=[it[3] for it in IR.items])
    for name, txt, src in texts:
        notes = NOTE_HEAD + txt + '\n'; n_txt = ntext(notes)
        if name == 'ins': put('ins', ask(S, cache, mp, x, notes=notes), nall + n_txt, n_text=n_txt, src_video=src, **common)
        kvm, nk, nd = drop_lowest(n_txt); assert nk + n_txt <= args.M, (nk, n_txt)
        put(name + '_m', ask(S, cache, mp, x, kv=kvm, notes=notes), nk + n_txt, n_text=n_txt, n_dropped=nd, src_video=src, **common); del kvm
    return res



KFD = os.path.join(B, 'results', args.kfdir); INSR = os.path.join(B, 'results', 'lvb_ins', 'rec')
KF4D = os.path.join(B, 'results', args.kf4dir)
assert args.write != 1 and not (args.write and args.insdir == 'lvb_ins/rec'), 'ovo_stream17: --write 0 (store only) or 2 (keyframe record); never overwrite ovo-14 records'
def sem_reads15(S, cache, mp, x, v, k, base, kind, chk, score, cnt, st_i, nst, full_tok, TS):
    """ovo-15 readings (no writing in this run): main; kf / kf_m (own keyframe record, +2K / same budget); kf_other_m (previous video of this
    part); ins_m (ovo-14 in-stream record); hr_m / old_m (offline high-res / old-caption records). All records are complete at the video end."""
    res = []; nall = len(kind)
    def put(name, lg, n_read, **extra):
        pred = int(lg.argmax()); r = dict(base, reading=name, logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'], correct=int(pred == x['gt']), n_read=int(n_read), **extra)
        r['retention'] = round(r['n_read'] / full_tok, 4); res.append(r)
    lg_main = ask(S, cache, mp, x); put('main', lg_main, nall, n_store=nst)
    qq = qtext(x)
    def ntext(nt): return len(proc.tokenizer.encode('\n' + nt + qq, add_special_tokens=False)) - len(proc.tokenizer.encode('\n' + qq, add_special_tokens=False))
    def drop_lowest(n):
        o = st_i[score[st_i].argsort()]; drop = o[:min(n, len(o))]; keepm = torch.ones(nall, dtype=torch.bool, device=DEV); keepm[drop] = False
        ki = keepm.nonzero().squeeze(1)
        return {li: (cache.layers[li].keys[:, :, ki], cache.layers[li].values[:, :, ki]) for li in FULL}, len(ki), len(drop)
    def ld(path, key):
        assert os.path.exists(path), ('missing record', path); R_ = json.load(open(path)); assert R_.get('max_caps', 0) == 0; return R_[key], R_
    kf, Rk = ld(f'{KFD}/{v}.json', 'multi'); assert Rk['video'] == v and Rk['B'] == 2048 and Rk['moments'] == 2 and Rk['evdir'].endswith('lvb_ins/rec') and Rk['zthr'] == 1.5
    kf4, Rk4 = ld(f'{KF4D}/{v}.json', 'multi'); assert Rk4['video'] == v and Rk4['B'] == 2048 and Rk4['moments'] == 4 and Rk4['evdir'].endswith('lvb_ins/rec')
    texts = [('kf', kf, v), ('kf4', kf4, v)]
    iv = vids.index(v)
    if iv > 0:
        ko, Ro_ = ld(f'{KFD}/{vids[iv - 1]}.json', 'multi'); assert Ro_['video'] != v; texts.append(('kf_other', ko, vids[iv - 1]))
    ins_, Ri_ = ld(f'{INSR}/{v}.json', 'record'); assert Ri_['zthr'] == 1.5 and Ri_['wmax'] == 120; texts.append(('ins', ins_, v))
    hr, Rh = ld(f'{HRD}/{v}.json', 'multi'); assert Rh.get('capdir', 'lvb_cap_hr') == 'lvb_cap_hr'; texts.append(('hr', hr, v))
    old, Rold = ld(f'{OLDD}/{v}.json', 'multi'); assert Rold.get('capdir') == 'lvb_cap'; texts.append(('old', old, v))
    for name, txt, src in texts:
        notes = NOTE_HEAD + txt + '\n'; n_txt = ntext(notes)
        if name == 'kf': put('kf', ask(S, cache, mp, x, notes=notes), nall + n_txt, n_text=n_txt, src_video=src)
        kvm, nk, nd = drop_lowest(n_txt); assert nk + n_txt <= args.M, (nk, n_txt)
        put(name + '_m', ask(S, cache, mp, x, kv=kvm, notes=notes), nk + n_txt, n_text=n_txt, n_dropped=nd, src_video=src); del kvm
    return res


def sem_reads17(S, cache, mp, x, v, k, base, kind, chk, score, cnt, st_i, nst, full_tok, TS):
    res = []; nall = len(kind)
    def put(name, lg, n_read, **extra):
        pred = int(lg.argmax()); r = dict(base, reading=name, logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'], correct=int(pred == x['gt']), n_read=int(n_read), **extra)
        r['retention'] = round(r['n_read'] / full_tok, 4); res.append(r)
    lg_main = ask(S, cache, mp, x); put('main', lg_main, nall, n_store=nst)
    if args.write != 2: return res
    qq = qtext(x)
    def ntext(nt): return len(proc.tokenizer.encode('\n' + nt + qq, add_special_tokens=False)) - len(proc.tokenizer.encode('\n' + qq, add_special_tokens=False))
    def drop_lowest(n):
        o = st_i[score[st_i].argsort()]; drop = o[:min(n, len(o))]; keepm = torch.ones(nall, dtype=torch.bool, device=DEV); keepm[drop] = False
        ki = keepm.nonzero().squeeze(1)
        return {li: (cache.layers[li].keys[:, :, ki], cache.layers[li].values[:, :, ki]) for li in FULL}, len(ki), len(drop)
    IR = RUN['ir']; own = IR.text(); assert own and IR.events and IR.events[-1][1] >= k, (v, k, IR.events[-1:] if IR.events else None)
    own2 = RUN['ir2'].text(); assert own2
    texts = [('rec', own, v), ('sem', own2, v)]
    iv = vids.index(v)
    if iv > 0:
        po = f'{INSD}/{RP(vids[iv - 1])}.json'; assert os.path.exists(po), ('missing other record', po)
        Ro_ = json.load(open(po)); assert Ro_['video'] == vids[iv - 1] != v and Ro_['mode'] == 2 and Ro_['moments'] == args.moments and Ro_['recB'] == args.recB and Ro_['zthr'] == args.zthr and Ro_['wmax'] == args.wmax
        assert Ro_['kpps'] == args.kpps and Ro_['kmax'] == args.kmax
        texts.append(('other', Ro_['record'], vids[iv - 1])); texts.append(('other_sem', Ro_['record_sem'], vids[iv - 1]))
    if not args.no_hr:
        Rh = json.load(open(f'{HRD}/{v}.json')); assert Rh['video'] == v and Rh.get('capdir', 'lvb_cap_hr') == 'lvb_cap_hr' and Rh['B'] == 2048 and Rh['max_caps'] == 0
        texts.append(('hr', Rh['multi'], v))
    for name, txt, src in texts:
        notes = NOTE_HEAD + txt + '\n'; n_txt = ntext(notes)
        if name in ('rec', 'sem', 'other'): put(name, ask(S, cache, mp, x, notes=notes), nall + n_txt, n_text=n_txt, src_video=src)
        kvm, nk, nd = drop_lowest(n_txt); assert nk + n_txt <= args.M, (nk, n_txt)
        put(name + '_m', ask(S, cache, mp, x, kv=kvm, notes=notes), nk + n_txt, n_text=n_txt, n_dropped=nd, src_video=src); del kvm
    return res


HINT_HEAD = ('Notes written while watching earlier parts of the video (they may be incomplete or inaccurate; use them only as background '
             'and rely on the video for details):\n')
def rec_at(path, k):
    R_ = json.load(open(path)); keep = []
    for ln in R_['record'].split('\n'):
        m_ = re.match(r'From (\d+):(\d+) to (\d+):(\d+):', ln)
        if m_ and int(m_[3]) * 60 + int(m_[4]) <= k + 1: keep.append(ln)
    return '\n'.join(keep), R_
def sem_reads19(S, cache, mp, x, v, k, base, kind, chk, score, cnt, st_i, nst, full_tok, TS):
    res = []; nall = len(kind)
    def put(name, lg, n_read, **extra):
        pred = int(lg.argmax()); r = dict(base, reading=name, logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'], correct=int(pred == x['gt']), n_read=int(n_read), **extra)
        r['retention'] = round(r['n_read'] / full_tok, 4); res.append(r)
    put('main', ask(S, cache, mp, x), nall, n_store=nst)
    qq = qtext(x)
    def ntext(nt): return len(proc.tokenizer.encode('\n' + nt + qq, add_special_tokens=False)) - len(proc.tokenizer.encode('\n' + qq, add_special_tokens=False))
    def drop(n, mode):
        o = st_i[score[st_i].argsort()] if mode == 'low' else st_i[torch.sort(chk[st_i], stable=True).indices]
        dr = o[:min(n, len(o))]; keepm = torch.ones(nall, dtype=torch.bool, device=DEV); keepm[dr] = False; ki = keepm.nonzero().squeeze(1)
        return {li: (cache.layers[li].keys[:, :, ki], cache.layers[li].values[:, :, ki]) for li in FULL}, len(ki), len(dr)
    RLD = os.path.join(B, 'results', args.recload)
    own, R_ = rec_at(f'{RLD}/{RP(v)}.json', k); assert R_['video'] == v and R_['mode'] == 2
    cut = int(own != R_['record'])
    reads = [('rec', NOTE_HEAD, own, None), ('rec_m', NOTE_HEAD, own, 'low'), ('hint', HINT_HEAD, own, None), ('hint_m', HINT_HEAD, own, 'low'),
             ('old_m', NOTE_HEAD, own, 'old'), ('old_hint_m', HINT_HEAD, own, 'old')]
    iv = vids.index(v); src_o = None
    if iv > 0:
        src_o = vids[iv - 1]; Ro_ = json.load(open(f'{RLD}/{RP(src_o)}.json')); assert Ro_['video'] == src_o != v
        reads += [('other_m', NOTE_HEAD, Ro_['record'], 'low'), ('other_hint_m', HINT_HEAD, Ro_['record'], 'low'), ('other_old_hint_m', HINT_HEAD, Ro_['record'], 'old')]
    for name, head, txt, mode in reads:
        notes = (head + txt + '\n') if txt else ''; n_txt = ntext(notes) if notes else 0; srcv = src_o if name.startswith('other') else v
        if mode is None: put(name, ask(S, cache, mp, x, notes=notes), nall + n_txt, n_text=n_txt, src_video=srcv, rec_cut=cut); continue
        kvm, nk, nd = drop(n_txt, mode); assert nk + n_txt <= args.M, (nk, n_txt)
        put(name, ask(S, cache, mp, x, kv=kvm, notes=notes), nk + n_txt, n_text=n_txt, n_dropped=nd, src_video=srcv, rec_cut=cut); del kvm
    return res


SUFFIX = "\nAnswer with the option's letter from the given choices directly."   # memc.answer
def ask2(S, c, mp, x, notes, mode, kv=None):
    """ovo-21: record forwarded in a first pass, question in a second pass (same token ids and positions as the one-pass reading).
    mode 'rs': DeltaNet recurrent + conv states restored to the pre-record values before the question (record seen only via full-attention KV);
    'so': record KV removed before the question, the state it produced kept (record seen only via the DeltaNet state); 'two': nothing restored."""
    st = lin_states(c); orig = kv_of(c)
    if kv is not None: set_kv(c, kv)
    if args.prompt == 'ours': pre_s = '\n' + notes; full_s = '\n' + notes + qtext(x) + SUFFIX + S['post']
    else: pre_s = notes; full_s = notes + qofficial(x) + S['post']
    enc = proc.tokenizer(full_s, add_special_tokens=False, return_offsets_mapping=True); full = list(enc['input_ids'])
    assert full == proc.tokenizer.encode(full_s, add_special_tokens=False)   # same ids as the one-pass reading
    npre = sum(1 for (a_, b_) in enc['offset_mapping'] if b_ <= len(pre_s))   # tokens wholly inside the record; a token spanning the boundary goes to pass 2
    tokfix = int(any(a_ < len(pre_s) < b_ for (a_, b_) in enc['offset_mapping']))
    n0 = c.layers[FULL[0]].keys.shape[2]
    try:
        sid = torch.tensor(full, device=DEV)
        p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        e1 = model.get_input_embeddings()(sid[None, :npre])
        lm(inputs_embeds=e1, position_ids=p[:, :, :npre], past_key_values=c, use_cache=True)
        assert c.layers[FULL[0]].keys.shape[2] == n0 + npre
        if mode == 'rs': set_lin(c, st)
        elif mode == 'so':
            for li in FULL:
                L_ = c.layers[li]; L_.keys = L_.keys[:, :, :n0]; L_.values = L_.values[:, :, :n0]
        else: assert mode == 'two', mode
        e2 = model.get_input_embeddings()(sid[None, npre:])
        h = lm(inputs_embeds=e2, position_ids=p[:, :, npre:], past_key_values=c, use_cache=True).last_hidden_state[:, -1]
        g = model.lm_head(h)[0].float()
        lg = torch.stack([torch.logsumexp(g[LET[L]], 0) for L in LETTERS])[:len(x['options'])].cpu()
    finally:
        set_kv(c, orig); set_lin(c, st)
    return lg, tokfix

LRE = re.compile(r'^(From \d+:\d+ to \d+:\d+: )(.*)$')
def rec_parts(txt, seed):
    lines = [l for l in txt.split('\n') if l.strip()]
    def st(l):
        m_ = re.match(r'From (\d+):(\d+) to', l); return int(m_[1]) * 60 + int(m_[2]) if m_ else 0
    lines = sorted(lines, key=st)
    out = {}
    out['notime'] = '\n'.join(LRE.match(l)[2] if LRE.match(l) else l for l in lines)
    out['tidx'] = '\n'.join((LRE.match(l)[1] + ' '.join(LRE.match(l)[2].split()[:8])) if LRE.match(l) else l for l in lines)
    if len(lines) >= 2:
        nt = [_ntok(l + '\n') for l in lines]; tot = sum(nt); cum = 0; best = (1e9, 1)
        for i in range(1, len(lines)):
            cum += nt[i - 1]; best = min(best, (abs(cum - tot / 2), i))
        i = best[1]; out['oldh'] = '\n'.join(lines[:i]); out['newh'] = '\n'.join(lines[i:])
    rng = np.random.RandomState(seed); perm = rng.permutation(len(lines))
    out['shuf'] = '\n'.join(lines[j] for j in perm)
    return out

def sem_reads21(S, cache, mp, x, v, k, base, kind, chk, score, cnt, st_i, nst, full_tok, TS):
    res = []; nall = len(kind); RD_ = set(args.reads.split(',')) if args.reads else None
    def want(nm): return RD_ is None or nm in RD_
    def put(name, lg, n_read, **extra):
        pred = int(lg.argmax()); r = dict(base, reading=name, logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'], correct=int(pred == x['gt']), n_read=int(n_read), **extra)
        r['retention'] = round(r['n_read'] / full_tok, 4); res.append(r)
    put('main', ask(S, cache, mp, x), nall, n_store=nst)
    qq = qtext(x)
    def ntext(nt): return len(proc.tokenizer.encode('\n' + nt + qq, add_special_tokens=False)) - len(proc.tokenizer.encode('\n' + qq, add_special_tokens=False))
    def drop(n):
        o = st_i[score[st_i].argsort()]
        dr = o[:min(n, len(o))]; keepm = torch.ones(nall, dtype=torch.bool, device=DEV); keepm[dr] = False; ki = keepm.nonzero().squeeze(1)
        return {li: (cache.layers[li].keys[:, :, ki], cache.layers[li].values[:, :, ki]) for li in FULL}, len(ki), len(dr)
    if args.keep_ts: return res   # timestamp-store run: visual-only reading
    RLD = os.path.join(B, 'results', args.recload)
    own, R_ = rec_at(f'{RLD}/{RP(v)}.json', k); assert R_['video'] == v and R_['mode'] == 2
    cut = int(own != R_['record'])
    texts = {'own': own}
    iv = vids.index(v); src_o = None
    if iv > 0:
        src_o = vids[iv - 1]; Ro_ = json.load(open(f'{RLD}/{RP(src_o)}.json')); assert Ro_['video'] == src_o != v; texts['other'] = Ro_['record']
    # (name, text key, budget: None = +2K / 'low' = same budget, mode: one / rs / so / two)
    reads = [('rec', 'own', None, 'one'), ('rec_m', 'own', 'low', 'one'), ('rec_rs', 'own', None, 'rs'), ('rec_m_rs', 'own', 'low', 'rs'),
             ('rec_so', 'own', None, 'so'), ('rec_two', 'own', None, 'two')]
    if 'other' in texts:
        reads += [('other', 'other', None, 'one'), ('other_m', 'other', 'low', 'one'), ('other_rs', 'other', None, 'rs'),
                  ('other_m_rs', 'other', 'low', 'rs'), ('other_so', 'other', None, 'so'), ('other_two', 'other', None, 'two')]
    if own:
        P_ = rec_parts(own, zlib.crc32(f'{v}|{k}'.encode()) % (2 ** 31))
        for nm in ['notime', 'tidx', 'oldh', 'newh', 'shuf']:
            if nm in P_:
                texts[nm] = P_[nm]; reads.append((nm, nm, None, 'one'))
    for name, key, bud, mode in reads:
        if not want(name): continue
        txt = texts[key]
        notes = (NOTE_HEAD + txt + '\n') if txt else ''
        if not notes and mode != 'one': continue
        n_txt = ntext(notes) if notes else 0; srcv = src_o if key == 'other' else v
        kvm = None; nk = nall; nd = 0
        if bud == 'low':
            kvm, nk, nd = drop(n_txt); assert nk + n_txt <= args.M, (nk, n_txt)
        extra = dict(n_text=n_txt, src_video=srcv, rec_cut=cut, n_dropped=nd)
        if mode == 'one':
            lg = ask(S, cache, mp, x, kv=kvm, notes=notes); tf = 0
        else:
            lg, tf = ask2(S, cache, mp, x, notes, mode, kv=kvm)
        put(name, lg, nk + (0 if mode == 'so' else n_txt), tokfix=tf, **extra)
        if kvm is not None: del kvm
    return res



def short_rec(txt, n, keep_time=True):
    """ovo-22: each record line cut to its time span + first n words (keep_time) or the first n words only; time order kept."""
    out = []
    for l in [l for l in txt.split('\n') if l.strip()]:
        m_ = LRE.match(l)
        if m_: out.append((m_[1] if keep_time else '') + ' '.join(m_[2].split()[:n]))
        else: out.append(' '.join(l.split()[:n]))
    return '\n'.join(out)

def sem_reads22(S, cache, mp, x, v, k, base, kind, chk, score, cnt, st_i, nst, full_tok, TS):
    res = []; nall = len(kind); RD_ = set(args.reads.split(',')) if args.reads else None
    def want(nm): return RD_ is None or nm in RD_
    def put(name, lg, n_read, **extra):
        pred = int(lg.argmax()); r = dict(base, reading=name, logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'], correct=int(pred == x['gt']), n_read=int(n_read), **extra)
        r['retention'] = round(r['n_read'] / full_tok, 4); res.append(r)
    put('main', ask(S, cache, mp, x), nall, n_store=nst)
    qq = qtext(x)
    def ntext(nt): return len(proc.tokenizer.encode('\n' + nt + qq, add_special_tokens=False)) - len(proc.tokenizer.encode('\n' + qq, add_special_tokens=False))
    def drop(n):
        o = st_i[score[st_i].argsort()]
        dr = o[:min(n, len(o))]; keepm = torch.ones(nall, dtype=torch.bool, device=DEV); keepm[dr] = False; ki = keepm.nonzero().squeeze(1)
        return {li: (cache.layers[li].keys[:, :, ki], cache.layers[li].values[:, :, ki]) for li in FULL}, len(ki), len(dr)
    RLD = os.path.join(B, 'results', args.recload)
    own, R_ = rec_at(f'{RLD}/{RP(v)}.json', k); assert R_['video'] == v and R_['mode'] == 2
    cut = int(own != R_['record'])
    texts = {'own': own, 's4': short_rec(own, 4), 's8': short_rec(own, 8), 's16': short_rec(own, 16), 'n8': short_rec(own, 8, keep_time=False)}
    iv = vids.index(v); src_o = None
    if iv > 0:
        src_o = vids[iv - 1]; Ro_ = json.load(open(f'{RLD}/{RP(src_o)}.json')); assert Ro_['video'] == src_o != v
        texts['other'] = Ro_['record']; texts['o8'] = short_rec(Ro_['record'], 8)
    # (name, text key, budget: None = extra tokens / 'low' = same budget, mode: one / rs / two)
    reads = [('rec_m', 'own', 'low', 'one'), ('rec_m_rs', 'own', 'low', 'rs'), ('rec_m_two', 'own', 'low', 'two'),
             ('s4_m', 's4', 'low', 'one'), ('s8_m', 's8', 'low', 'one'), ('s16_m', 's16', 'low', 'one'), ('n8_m', 'n8', 'low', 'one'),
             ('s8_m_rs', 's8', 'low', 'rs'), ('s8_m_two', 's8', 'low', 'two'), ('s8', 's8', None, 'one')]
    if 'other' in texts:
        reads += [('other_m', 'other', 'low', 'one'), ('o8_m', 'o8', 'low', 'one'), ('o8_m_rs', 'o8', 'low', 'rs'), ('o8_m_two', 'o8', 'low', 'two')]
    for name, key, bud, mode in reads:
        if not want(name): continue
        txt = texts[key]
        notes = (NOTE_HEAD + txt + '\n') if txt else ''
        if not notes and mode != 'one': continue
        n_txt = ntext(notes) if notes else 0; srcv = src_o if key in ('other', 'o8') else v
        kvm = None; nk = nall; nd = 0
        if bud == 'low' and n_txt:
            kvm, nk, nd = drop(n_txt); assert nk + n_txt <= args.M, (nk, n_txt)
        extra = dict(n_text=n_txt, src_video=srcv, rec_cut=cut, n_dropped=nd)
        if mode == 'one':
            lg = ask(S, cache, mp, x, kv=kvm, notes=notes); tf = 0
        else:
            lg, tf = ask2(S, cache, mp, x, notes, mode, kv=kvm)
        put(name, lg, nk + n_txt, tokfix=tf, **extra)
        if kvm is not None: del kvm
    return res



def run_video(v, S, wh, prev_store, only_other=False, have=frozenset()):
    seed = args.seed * 100003 + vids.index(v); torch.manual_seed(seed); gen.manual_seed(seed)   # same store when re-streamed or resumed
    qs = sorted(byv[v], key=lambda x: x['realtime']); at = {}
    for x in qs: at.setdefault(nvis(x['realtime']) - 1, []).append(x)
    nC = len(S['spans']); P = S['P']; ids = S['ids']
    vis_tok = [int((ids[a:b] == VTOK).sum()) for a, b in S['spans']]; chunk_tok = [b - a for a, b in S['spans']]
    WN = INF if args.cond == 'full' else (args.M - P if args.cond == 'window' else args.recent)
    t0 = time.time(); TS = {}
    RUN['ir'] = InRec(); RUN['ir2'] = SemRec(); RUN['cf'] = {}
    if args.write == 2:
        _vr0 = VideoReader(byv[v][0]['video'], ctx=dcpu(0)); _h0, _w0 = _vr0[0].shape[:2]; del _vr0
        _W, _H = kdims(_w0, _h0, args.klo, args.khi); VRH.clear()
        VRH['vr'] = VideoReader(byv[v][0]['video'], ctx=dcpu(0), width=_W, height=_H)
        VRH['fps'] = VRH['vr'].get_avg_fps(); VRH['n'] = len(VRH['vr']); VRH['wh'] = (_W, _H)
    with torch.no_grad():
        cache = fwd(S, 0, P, None)
        kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
        score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
        pos = S['pos'][:, 0, :P].clone(); isv = torch.zeros(P, dtype=torch.bool, device=DEV); H23 = {}; ngroups = []; nvt = []; dsc = torch.zeros(P, device=DEV)
        for k in range(nC):
            a, b = S['spans'][k]
            CAP['on'] = args.cond == 'store'; CAP['H'] = {}
            need_drift = args.cond == 'deltas' or (args.cond == 'store' and args.score == 'drift')
            if need_drift: Sb = {i: cache.layers[i].recurrent_states.clone() for i in LIN}   # state after the previous chunk (or the text prefix)
            cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
            drift = 0.0
            if need_drift:   # DeltaS eq. 3: mean over linear-attention layers of ||S_after - S_before||_F / ||S_before||_F
                drift = float(torch.stack([(cache.layers[i].recurrent_states.float() - Sb[i].float()).norm() / Sb[i].float().norm().clamp_min(1e-12) for i in LIN]).mean()); del Sb
            kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
            score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
            use = torch.cat([use, torch.zeros(L, device=DEV)]); pos = torch.cat([pos, S['pos'][:, 0, a:b]], 1); isv = torch.cat([isv, ids[a:b] == VTOK])
            dsc = torch.cat([dsc, torch.full((L,), min(drift, 1e9), device=DEV)])
            if args.cond == 'store':
                H = CAP['H']; H23[k] = H[23][ids[a:b] == VTOK].clone(); tot = 0
                for li in FULL: tot = tot + att(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys).sum((0, 1))
                use += tot * ((kind == 2) & (chk != k)).float()
            # eviction: oldest recent chunks leave the recent region until it fits (kind 3 = dropped)
            keep = torch.ones(len(kind), dtype=torch.bool, device=DEV)
            while True:
                rec = kind == 2; rchunks = torch.unique(chk[rec])
                if int(rec.sum()) <= WN or len(rchunks) <= 1: break
                kk = int(rchunks.min()); m = rec & (chk == kk)
                if args.cond == 'window': keep &= ~m; kind[m] = 3
                elif args.cond == 'random': kind[m] = 1; score[m] = torch.rand(int(m.sum()), generator=gen, device=DEV)
                elif args.cond == 'deltas': kind[m] = 1; score[m] = dsc[m]
                else: kind[m] = 4; score[m] = use[m]                 # pending: whole chunk kept, later-use frozen at eviction
            if args.cond == 'store':
                while int(keep.sum()) > args.M and bool((kind == 4).any()):
                    kk = int(chk[kind == 4].min()); m = (kind == 4) & (chk == kk)
                    mi = m.nonzero().squeeze(1); lv = mi[isv[mi]]; uv = use[lv]; Hk = H23.pop(kk); G = [torch.tensor([i], device=DEV) for i in range(len(lv))] if args.nogroup else group(Hk); ngroups.append(len(G)); nvt.append(len(lv))
                    kind[m] = 3; keep[mi] = False
                    for g in G:
                        r = lv[g[uv[g].argmax()]]; kind[r] = 1; keep[r] = True; cnt[r] = len(g)
                        score[r] = uv[g].sum() if args.score == 'use' else dsc[r] + 1e-6 * len(g)   # drift: chunk score, larger groups first within a chunk
                    if args.keep_ts:   # ovo-21: non-visual tokens of this chunk stay, scored as its best group
                        lt = mi[~isv[mi]]
                        if len(lt):
                            best = max(float(uv[g].sum()) for g in G) if len(G) else 0.0
                            kind[lt] = 1; keep[lt] = True; cnt[lt] = 1; score[lt] = best
            if args.cond in ('random', 'store', 'deltas'):
                cap_ = max(0, args.M - P - int((kind == 2).sum()) - int(((kind == 4) & keep).sum())); st_ = (kind == 1) & keep
                if int(st_.sum()) > cap_:
                    si = st_.nonzero().squeeze(1)
                    if args.cond == 'random' and args.redraw: score[si] = torch.rand(len(si), generator=gen, device=DEV)
                    keep[si[~select(si, chk[si], score[si], cap_)]] = False
            if not bool(keep.all()):
                ki = keep.nonzero().squeeze(1)
                for li in FULL:
                    Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, ki]; Lr.values = Lr.values[:, :, ki]
                kind, chk, score, cnt, use, pos, isv, dsc = kind[ki], chk[ki], score[ki], cnt[ki], use[ki], pos[:, ki], isv[ki], dsc[ki]
            assert int(kind.eq(3).sum()) == 0 and cache.layers[FULL[0]].keys.shape[2] == len(kind)
            for kk in [c for c in H23 if not bool(((chk == c) & ((kind == 2) | (kind == 4))).any())]: H23.pop(kk)   # free grouping inputs of chunks no longer pending
            if args.cond != 'full': assert len(kind) <= args.M, (len(kind), args.M)
            if args.write:
                IR = RUN['ir']; tw = time.time(); endk = None; why = None
                f_ = H23[k].float().mean(0) if k in H23 else None; (RUN['cf'].__setitem__(k, f_) if f_ is not None else None)
                isb = IR.boundary(f_, k) if f_ is not None else False
                if isb: endk = k - 1; why = 'boundary'
                elif k - IR.e0 + 1 >= args.maxev: endk = k; why = 'max'
                elif k in at and k >= IR.e0: endk = k; why = 'flush'
                if endk is not None and endk >= IR.e0:
                    a_, b_ = IR.e0, endk + 1
                    if args.write == 2:   # ovo-17: transient high-res frame pairs of this event, fresh-context writer
                        ts_ = []
                        nm_ = args.moments if args.moments > 0 else min(args.kmax, max(4, math.ceil((b_ - a_) * args.kpps - 1e-9))); nm_ = min(nm_, max(1, int(b_ - a_)))   # no duplicate pairs on very short events
                        for i_ in range(nm_):
                            t1_ = a_ + (i_ + 0.5) * (b_ - a_) / nm_; t1_ = max(a_, min(t1_, b_ - 1.0)); ts_ += [t1_, t1_ + 0.5]
                        assert min(ts_) >= a_ - 1e-6 and max(ts_) <= b_ - 0.5 + 1e-6 and b_ <= k + 1, (v, a_, b_, ts_, k)   # only frames already streamed
                        td_ = time.time(); fr_ = VRH['vr'].get_batch([min(VRH['n'] - 1, int(round(t_ * VRH['fps']))) for t_ in ts_]).asnumpy(); IR.dt += time.time() - td_
                        torch.cuda.synchronize(); tw = time.time()
                        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                            txt, np_, nv_, ng_, hit_ = kf_write(fr_, a_, b_, IR.text() or '(none yet)')
                        torch.cuda.synchronize(); IR.vtok += nv_; IR.npairs += nm_
                    else:
                      with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        txt, np_, ng_, hit_ = write_gen(S, cache, maxpos(S, k), WPROMPT.format(notes=IR.text() or '(none yet)', a=mmss(a_), b=mmss(b_)), args.wmax)
                    IR.ptok += np_; IR.gtok += ng_; IR.hits += hit_; IR.events.append((a_, b_, txt)); IR.nb[why] += 1; IR.wt += time.time() - tw
                    IR.add(a_, b_, txt)
                    fe_ = [RUN['cf'].pop(cc) for cc in range(a_, b_) if cc in RUN['cf']]; assert fe_, (v, a_, b_)
                    RUN['ir2'].add(a_, b_, txt, torch.stack(fe_).mean(0)); RUN['ir2'].e0 = endk + 1; IR.e0 = endk + 1
                if k in at: save_rec(v, IR, t0, nC)   # record saved before this chunk's question rows are written
            for x in at.get(k, []):
                if x['id'] in DONE and not only_other: continue
                mp = maxpos(S, k); full_tok = P + sum(chunk_tok[:k + 1])
                ist = (kind == 1) | (kind == 4); nst = int(ist.sum()); nrec = int((kind == 2).sum())
                pre_i = (kind == 0).nonzero().squeeze(1); rec_i = (kind == 2).nonzero().squeeze(1); st_i = ist.nonzero().squeeze(1)
                base = dict(kind='q', script='ovo_stream22', keep_ts=args.keep_ts, capdir=args.capdir, redraw=args.redraw, nogroup=args.nogroup, qfile=args.qfile, cond=args.cond, score_kind=args.score, buckets=args.buckets, prompt=args.prompt, align=args.align, M=args.M, id=x['id'], task=x['task'], track=x['track'], video=v, realtime=x['realtime'],
                            nvis=k + 1, full_tokens=full_tok, n_prefix=P, n_recent=nrec)
                base['n_ts_store'] = int(((kind == 1) & ~isv).sum())
                base['store_fp'] = int(zlib.crc32(chk[st_i].cpu().numpy().tobytes() + torch.round(score[st_i].float() * 1e4).cpu().numpy().tobytes()))
                if x['id'] in have: continue
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(zlib.crc32(f'{v}|{k}'.encode()))   # text-stream query draws fixed per (video, question chunk); stream RNG untouched
                    out = sem_reads22(S, cache, mp, x, v, k, base, kind, chk, score, cnt, st_i, nst, full_tok, TS)
                out.sort(key=lambda r: r['reading'] == 'main'); wall(out)
        if args.write: save_rec(v, RUN['ir'], t0, nC)
        snap = None
        if False:   # no donor snapshots in ovo_stream7
            st_i = ((kind == 1) | (kind == 4)).nonzero().squeeze(1)
            snap = dict(video=v, K=[cache.layers[li].keys[:, :, st_i].cpu() for li in FULL], V=[cache.layers[li].values[:, :, st_i].cpu() for li in FULL],
                        pos=pos[:, st_i].cpu(), score=score[st_i].cpu())
    t1 = time.time()
    if not only_other:
        if not all(98 <= t <= 112 for t in vis_tok): print('WARN visual tokens per chunk outside 98-112', v, min(vis_tok), max(vis_tok), flush=True)
        w(dict(kind='video', cond=args.cond, M=args.M, video=v, chunks=nC, wh=list(wh), P=P, vis_tok_mean=float(np.mean(vis_tok)), vis_tok_min=min(vis_tok),
               vis_tok_max=max(vis_tok), chunk_tok_mean=float(np.mean(chunk_tok)), sec_stream=round(t1 - t0, 1), sec_per_chunk=round((t1 - t0) / nC, 3),
               mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1),
               groups_per_chunk_mean=float(np.mean(ngroups)) if ngroups else None, groups_per_chunk_min=min(ngroups) if ngroups else None,
               visual_per_grouped_chunk=float(np.mean(nvt)) if nvt else None))
    del cache; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return snap

def load_snap(i):
    f = f'{DON}/{i}.pt'
    return torch.load(f, weights_only=False) if os.path.exists(f) else None

todo = [i for i, v in enumerate(vids) if not all(x['id'] in DONE for x in byv[v])]
if False and todo and todo[0] > 0 and not os.path.exists(f'{DON}/{todo[0] - 1}.pt'):
    todo = [todo[0] - 1] + todo          # donor snapshot of the previous video is missing: re-stream it (its questions are skipped)
fallback = [load_snap(0), load_snap(1)] if args.cond == 'store' else []
print('cond', args.cond, 'M', args.M, 'videos', len(vids), 'todo', len(todo), flush=True)
ex = ThreadPoolExecutor(1); fut = {}
def prefetch(j):
    if j < len(todo) and todo[j] not in fut: fut[todo[j]] = ex.submit(build_cpu, vids[todo[j]])
prefetch(0)
for j, i in enumerate(todo):
    v = vids[i]; Bc, wh = fut.pop(i).result(); prefetch(j + 1)
    S = build_gpu(Bc); del Bc
    prev = load_snap(i - 1) if (args.cond == 'store' and i > 0) else None
    snap = run_video(v, S, wh, prev)
    if snap is not None:
        torch.save(snap, f'{DON}/{i}.pt.tmp'); os.replace(f'{DON}/{i}.pt.tmp', f'{DON}/{i}.pt')
        if i < 2: fallback[i] = snap
        if i - 2 > 1 and os.path.exists(f'{DON}/{i - 2}.pt'): os.remove(f'{DON}/{i - 2}.pt')   # keep 0 and 1 (fallback donors) and the latest two
    print(j + 1, '/', len(todo), v, 'chunks', len(S['spans']), flush=True); del S
# the first (longest) video had no donor: re-stream it with the second video's store (other_store reading only)
if False:   # no other_store re-stream in ovo_stream7
    have = rows('other_store') | rows('other_store_unmatched')
    if not all(x['id'] in have for x in byv[vids[0]]) and load_snap(1) is not None:
        fallback = [None, load_snap(1)]
        Bc, wh = build_cpu(vids[0]); S = build_gpu(Bc)
        run_video(vids[0], S, wh, load_snap(1), only_other=True, have=frozenset(have))
print('ALL_DONE', flush=True)
