"""ovo_stream54.py (ovo-54) = ovo_stream7.py (md5 a87d79928975deb51dfcb72e5473f29d) with (1) boost_oracle mask fixed for point evidence
(ev_a == ev_b: boost the 1-s chunk containing that second; other spans unchanged), (2) --seed_index (ovo-04 per-video seeds),
(3) --vidlist, (4) --boost_only (skip caption readings). Everything else identical."""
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
ap.add_argument('--seed_index', default='', help='json {video: index in its ovo-03/ovo-04 part list}; per-video seed as ovo-04')
ap.add_argument('--vidlist', default='', help='comma-separated video_rel list (ovo-54 selected videos)')
ap.add_argument('--boost_only', type=int, default=0, help='1: answer only main, sdpa_ref, logcount and the boost readings')
args = ap.parse_args()
assert args.cond == 'store' and args.score == 'use' and args.buckets == 0 and not args.nogroup, 'ovo_stream7 runs on store A only'
assert args.prompt == 'ours', 'the text stream (ask_text) always uses the ours prompt'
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
SIDX = json.load(open(args.seed_index)) if args.seed_index else None
if args.vidlist:
    vids = [u for u in args.vidlist.split(',') if u]
elif args.videos:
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
CAPD = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/lvb_cap'
ALLV = sorted(u for u in {json.loads(l)['video_rel'] for l in open(f'{B}/data/lvb_full_stream.jsonl')} if os.path.exists(f'{CAPD}/{u}.json'))   # other-video mapping over all 103 LVBench videos
for _v in vids: assert os.path.exists(f'{CAPD}/{_v}.json'), ('missing captions', _v)
print('videos with captions', len(ALLV), 'of 103', flush=True)
assert set(vids) <= set(ALLV), 'videos without captions'
assert not any('\n(A)' in x['question'] for x in Q), 'question field must hold the stem only'
n_ev = sum(x.get('ev_a') is not None and x.get('ev_b') is not None for x in Q); print('questions with evidence', n_ev, 'of', len(Q), flush=True)
if 'smoke' not in OUT: assert n_ev > 0, 'no ev_a/ev_b in qfile'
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
def sem_reads(S, cache, mp, x, v, k, base, kind, chk, score, cnt, st_i, nst, full_tok, TS):
    """all readings for one question; returns result rows (main written last)"""
    res = []; nall = len(kind)
    def put(name, lg, n_read, **extra):
        pred = int(lg.argmax()); r = dict(base, reading=name, logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'], correct=int(pred == x['gt']), n_read=int(n_read), **extra)
        r['retention'] = round(r['n_read'] / full_tok, 4); res.append(r)
    lg_main = ask(S, cache, mp, x); put('main', lg_main, nall, n_store=nst)
    Cv = visible_caps(v, k); nS = len(Cv['captions'])
    if nS == 0:   # keep question sets equal across readings (does not occur on LVBench: questions at the video end)
        res[-1]['n_captions'] = 0
        for nm in SEM_NAMES: put(nm, lg_main, nall, n_captions=0, fallback=1)
        return res
    Cfull_o = CAPS[OTHER[v]]
    spans = Cv['chunk_times']; qq = qtext(x)
    rng = np.random.default_rng(zlib.crc32(f"{v}|{x['id']}".encode()))
    has_ev = x.get('ev_a') is not None and x.get('ev_b') is not None
    ea, eb = sorted([float(x['ev_a']), float(x['ev_b'])]) if has_ev else (None, None)
    def hit(sel): return None if not has_ev else int(any(spans[j][1] > ea and spans[j][0] < eb for j in sel))
    stm = (kind == 1) | (kind == 4)
    def span_mask(sel):
        m = torch.zeros(nall, dtype=torch.bool, device=DEV)
        for j in sel: a_, b_ = spans[j]; m |= (chk >= a_) & (chk < b_)
        return m & stm
    common = dict(n_captions=nS, other_video=OTHER[v])
    # ---- attention boost (ms-63), all through SDPA; sdpa_ref also measures the unboosted attention share of every boost set
    bodies = [c_.strip() for c_ in Cv['captions']]
    qnt = re.sub(r'\d{1,3}:\d{2}(:\d{2})?', ' ', qq); tf = tf_scores(bodies, qnt)
    top3 = np.argsort(-tf)[:3].tolist(); rnd3 = rng.choice(nS, min(3, nS), replace=False).tolist()
    tq = qtime(x['question']); k0 = None if tq is None else next((j for j, (a_, b_) in enumerate(spans) if a_ <= tq < b_), None)
    tsel = [j for j in (k0 - 1, k0, k0 + 1) if 0 <= j < nS] if k0 is not None else top3
    boosts = [('boost_tfidf3', span_mask(top3), hit(top3)), ('boost_rand3', span_mask(rnd3), hit(rnd3)), ('boost_time', span_mask(tsel), hit(tsel))]
    if has_ev:   # ovo-54: point evidence (ea == eb) -> the 1-s chunk that contains that second; spans unchanged from ovo-04
        om = (chk == int(math.floor(ea))) if ea == eb else (((chk + 1) > ea) & (chk < eb))
        boosts.append(('boost_oracle', om & stm, 1))
    lg_ref = ask(S, cache, mp, x, sdpa=True, mask={nm: m for nm, m, _ in boosts}); mass_ref = dict(BST['mass'])
    put('sdpa_ref', lg_ref, nall, tf_max=round(float(tf.max()), 4), **common)
    # log-count bias (counts without copies): each grouped representative read once, +log(group size) on its attention logits, same KV read as main
    lcb = torch.log(cnt.float().clamp_min(1)) * stm.float()
    put('logcount', ask(S, cache, mp, x, sdpa=True, bias=lcb), nall, n_grouped=int(((cnt > 1) & stm).sum()), count_sum=int(cnt[stm].sum()), **common)
    la = math.log(args.alpha)
    for name, m, h in boosts:
        nb = int(m.sum())
        if nb == 0: put(name, lg_ref, nall, n_boost=0, mass=0.0, mass_ref=0.0, hit=h, has_time=tq is not None, **common); continue
        lg = ask(S, cache, mp, x, sdpa=True, bias=m.float() * la, mask={name: m})
        put(name, lg, nall, n_boost=nb, mass=round(BST['mass'][name], 5), mass_ref=round(mass_ref.get(name, 0.0), 5), hit=h, has_time=tq is not None, **common)
    if args.boost_only: return res
    # ---- retrieved caption text (ms-56 reference)
    def ntext(nt): return len(proc.tokenizer.encode('\n' + nt + qq, add_special_tokens=False)) - len(proc.tokenizer.encode('\n' + qq, add_special_tokens=False))
    T_own = [f"From {mmss(a_)} to {mmss(b_)}: {c_.strip()}" for (a_, b_), c_ in zip(spans, Cv['captions'])]
    sel = tfidf_top(T_own, qq, args.ncap); notes = NOTE_HEAD + '\n'.join(T_own[i] for i in sel) + '\n'; n_txt = ntext(notes)
    put('cap_text', ask(S, cache, mp, x, notes=notes), nall + n_txt, n_text=n_txt, hit=hit(sel), **common)
    def drop_lowest(n):   # KV without the n lowest-score store entries (time order kept)
        o = st_i[score[st_i].argsort()]; drop = o[:min(n, len(o))]; keepm = torch.ones(nall, dtype=torch.bool, device=DEV); keepm[drop] = False
        ki = keepm.nonzero().squeeze(1)
        return {li: (cache.layers[li].keys[:, :, ki], cache.layers[li].values[:, :, ki]) for li in FULL}, len(ki), len(drop)
    kvm, nk, nd = drop_lowest(n_txt); assert nk + n_txt <= args.M, (nk, n_txt)
    put('cap_text_matched', ask(S, cache, mp, x, kv=kvm, notes=notes), nk + n_txt, n_text=n_txt, n_dropped=nd, hit=hit(sel), **common); del kvm
    def other_body(j, nt):   # ms-56 cap_tokens rule: other-video bodies from index j on, cut / extended to nt tokens
        ids_, jj = [], j
        while len(ids_) < nt:
            ids_ += proc.tokenizer.encode(Cfull_o['captions'][jj % len(Cfull_o['captions'])].strip() + ' ', add_special_tokens=False); jj += 1
        return proc.tokenizer.decode(ids_[:nt]).strip()
    nown = lambda j: len(proc.tokenizer.encode(Cv['captions'][j].strip(), add_special_tokens=False))
    notes_o = NOTE_HEAD + '\n'.join(f"From {mmss(spans[i][0])} to {mmss(spans[i][1])}: {other_body(i, nown(i))}" for i in sel) + '\n'; n_o = ntext(notes_o)
    put('cap_text_other', ask(S, cache, mp, x, notes=notes_o), nall + n_o, n_text=n_o, n_text_own=n_txt, **common)
    selr = sorted(rng.choice(nS, min(args.ncap, nS), replace=False).tolist()); notes_r = NOTE_HEAD + '\n'.join(T_own[i] for i in selr) + '\n'; n_r = ntext(notes_r)
    put('cap_text_rand', ask(S, cache, mp, x, notes=notes_r), nall + n_r, n_text=n_r, hit=hit(selr), **common)
    # ---- separate text stream (ms-56 reads 1 and 2), built once per question chunk
    if k not in TS:
        TS.clear(); TS[k] = (text_stream(Cv, None, mp), text_stream(Cv, Cfull_o, mp))
    (tc, ckv, tstore, tmp, ntok), (tco, ckvo, tstoreo, tmpo, ntoko) = TS[k]
    def with_ckv(ck, kvbase=None):
        out = {}
        for j, li in enumerate(FULL):
            Kb, Vb = (cache.layers[li].keys, cache.layers[li].values) if kvbase is None else kvbase[li]
            out[li] = (torch.cat([ck[j][0], Kb], 2), torch.cat([ck[j][1], Vb], 2))
        return out
    nck, ncko = int(ckv[0][0].shape[2]), int(ckvo[0][0].shape[2])
    put('cap_kv', ask(S, cache, mp, x, kv=with_ckv(ckv)), nall + nck, n_capkv=nck, caption_tokens=ntok, **common)
    put('cap_kv_other', ask(S, cache, mp, x, kv=with_ckv(ckvo)), nall + ncko, n_capkv=ncko, caption_tokens=ntoko, **common)
    kvm, nk, nd = drop_lowest(nck + NTP); assert nk + nck + NTP <= args.M and ncko == nck, (nk, nck, ncko)
    lg_vm = ask(S, cache, mp, x, kv=kvm)   # visual pass with nck + NTP store entries dropped (budget for the fused reading)
    put('cap_kv_matched', ask(S, cache, mp, x, kv=with_ckv(ckv, kvm)), nk + nck, n_capkv=nck, n_dropped=nd, **common); del kvm
    no = len(x['options'])
    to = ask_text(tc, tstore, tmp, qq)[:no].float().cpu(); tx = ask_text(tco, tstoreo, tmpo, qq)[:no].float().cpu()
    put('text_alone', to, nck + NTP, **common); put('text_alone_other', tx, ncko + NTP, **common)
    put('fuse_text', lg_main.log_softmax(0) + to.log_softmax(0), nall + nck + NTP, **common)
    put('fuse_text_other', lg_main.log_softmax(0) + tx.log_softmax(0), nall + ncko + NTP, **common)
    put('fuse_text_matched', lg_vm.log_softmax(0) + to.log_softmax(0), nk + nck + NTP, n_dropped=nd, **common)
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

def run_video(v, S, wh, prev_store, only_other=False, have=frozenset()):
    seed = args.seed * 100003 + (int(SIDX[v]) if SIDX is not None else vids.index(v)); torch.manual_seed(seed); gen.manual_seed(seed)   # ovo-54: ovo-04 per-video seed
    qs = sorted(byv[v], key=lambda x: x['realtime']); at = {}
    for x in qs: at.setdefault(nvis(x['realtime']) - 1, []).append(x)
    nC = len(S['spans']); P = S['P']; ids = S['ids']
    vis_tok = [int((ids[a:b] == VTOK).sum()) for a, b in S['spans']]; chunk_tok = [b - a for a, b in S['spans']]
    WN = INF if args.cond == 'full' else (args.M - P if args.cond == 'window' else args.recent)
    t0 = time.time(); TS = {}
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
            for x in at.get(k, []):
                if x['id'] in DONE and not only_other: continue
                mp = maxpos(S, k); full_tok = P + sum(chunk_tok[:k + 1])
                ist = (kind == 1) | (kind == 4); nst = int(ist.sum()); nrec = int((kind == 2).sum())
                pre_i = (kind == 0).nonzero().squeeze(1); rec_i = (kind == 2).nonzero().squeeze(1); st_i = ist.nonzero().squeeze(1)
                base = dict(kind='q', script='ovo_stream54', point_fix=1, redraw=args.redraw, nogroup=args.nogroup, qfile=args.qfile, cond=args.cond, score_kind=args.score, buckets=args.buckets, prompt=args.prompt, align=args.align, M=args.M, id=x['id'], task=x['task'], track=x['track'], video=v, realtime=x['realtime'],
                            nvis=k + 1, full_tokens=full_tok, n_prefix=P, n_recent=nrec)
                if x['id'] in have: continue
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(zlib.crc32(f'{v}|{k}'.encode()))   # text-stream query draws fixed per (video, question chunk); stream RNG untouched
                    out = sem_reads(S, cache, mp, x, v, k, base, kind, chk, score, cnt, st_i, nst, full_tok, TS)
                out.sort(key=lambda r: r['reading'] == 'main'); wall(out)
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
