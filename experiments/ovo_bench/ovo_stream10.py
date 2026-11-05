"""ovo_stream10.py (ovo-08, card 5 first step): ovo_stream6.py store A stream (the stream itself is unchanged) with answer-time readings that
swap the DeltaNet layers' recurrent + conv states. State donor = the previous video of this part (its end-of-video states, saved in the donor
snapshot next to its store); the first video of a part is re-streamed at the end with the second video as donor (as other_store in ovo_stream6).
Readings (store_count dropped):
  main, no_store, other_store, state_reset   as ovo_stream6
  no_store_state_reset     sink + recent only, DeltaNet states zeroed
  own_state_roundtrip      as main, own states copied to CPU and set back through the swap path (check: must equal main)
  other_state              own store + own recent, DeltaNet states of the donor video
  no_store_other_state     sink + recent only, DeltaNet states of the donor video
  other_store_other_state  donor store (top by score, re-rotated to own store positions exactly as other_store) + own recent, donor states
Pre-registered: store gain under the other state = other_state - no_store_other_state; under its own state = main - no_store.
------------------------------------------------------------------------------------------------------------------------------------------
Base (ovo_stream6.py):
OVO-Bench (real-time 6 tasks + backward 3 tasks, 1,468 MCQ) streaming evaluation on frozen Qwen3.5-9B in the mainstream (DeltaS-aligned) setting.
2 fps, two frames per chunk (1 s), each frame resized to multiples of 32 px so that a chunk has 98-112 visual tokens, chunk-level timestamps from the
processor. Per full-attention layer budget M tokens (the template prefix before the first chunk acts as the sink and counts toward M).
Only chunks that end at or before the question time are seen. After answering, question KV is dropped and the DeltaNet state restored.
Conditions (one stream each):
  full    no eviction
  window  sink + most recent M - sink tokens (chunk granularity)
  random  sink + most recent R tokens + uniformly random older tokens up to M
  store   sink + most recent R tokens + grouped real representatives ranked by later-use (attention received while in the recent window;
          visual tokens of an evicted chunk grouped by layer-23-input cosine > 0.7; representative = member with highest later-use,
          group score = summed later-use, count = group size). Grouping is lazy: an evicted chunk is kept whole (pending, count 1)
          until the cache exceeds M, then the oldest pending chunks are grouped first; store entries are then trimmed by score.
          Readings at question time from the same stream:
            main         as streamed
            store_count  top entries by score with counts read as copies, expanded total <= M - sink - recent
            no_store     sink + recent only
            other_store  same number of store entries taken from the previous video of this part (top by score), re-rotated to the
                         positions of this video's store entries (time order matched)
            state_reset  as streamed, DeltaNet recurrent + conv states zeroed
Budget reported per question = all KV tokens read at answer time (copies expanded); retention = that / full-prefix tokens.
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
ap.add_argument('--qfile', default='data/ovo_mcq_rtbt.jsonl', help='question file under ovo_bench/ (LVBench: data/lvb_mcq76_stream.jsonl)')
ap.add_argument('--prompt', default='ours', choices=['ours', 'official'])
ap.add_argument('--align', default='chunk', choices=['chunk', 'end'], help='chunk: chunk k (frames k, k+0.5 s) seen if k+1 <= t; end: seen if its last frame k+0.5 <= t')
args = ap.parse_args()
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
GPU = torch.cuda.get_device_name()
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

def ask(S, c, mp, x, kv=None, zero_state=False, lin=None):
    """score one question on cache c (optionally with temporary per-layer KV, zeroed DeltaNet state, or another video's DeltaNet state
    lin = {layer: (recurrent, conv)}); cache restored afterwards."""
    st = lin_states(c); orig = kv_of(c)
    if kv is not None: set_kv(c, kv)
    if lin is not None:
        assert not zero_state and set(lin) == set(LIN)
        for i in LIN: assert lin[i][0].shape == st[i][0].shape and lin[i][1].shape == st[i][1].shape, i
        set_lin(c, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in lin.items()})
    if zero_state:
        for i in LIN:
            c.layers[i].recurrent_states = torch.zeros_like(c.layers[i].recurrent_states); c.layers[i].conv_states = torch.zeros_like(c.layers[i].conv_states)
    if args.prompt == 'ours': lg = answer(S, c, mp, qtext(x))[0][:len(x['options'])].float().cpu()
    else:
        sid = torch.tensor(proc.tokenizer.encode(qofficial(x) + S['post'], add_special_tokens=False), device=DEV)
        e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        h = lm(inputs_embeds=e, position_ids=p, past_key_values=c, use_cache=True).last_hidden_state[:, -1]; g = model.lm_head(h)[0].float()
        lg = torch.stack([torch.logsumexp(g[LET[L]], 0) for L in LETTERS])[:len(x['options'])].cpu()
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

def rows(reading):
    out = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try: r = json.loads(l)
            except Exception: continue          # truncated last line after a kill
            if r.get('kind') == 'q' and r['reading'] == reading: out.add(r['id'])
    return out
DONE = rows('main'); fo = open(OUT, 'a')
DON = f'{OD}/donor_{os.path.basename(OUT)}'
if args.cond == 'store': os.makedirs(DON, exist_ok=True)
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
    seed = args.seed * 100003 + vids.index(v); torch.manual_seed(seed); gen.manual_seed(seed)   # same store when re-streamed or resumed
    qs = sorted(byv[v], key=lambda x: x['realtime']); at = {}
    for x in qs: at.setdefault(nvis(x['realtime']) - 1, []).append(x)
    nC = len(S['spans']); P = S['P']; ids = S['ids']
    vis_tok = [int((ids[a:b] == VTOK).sum()) for a, b in S['spans']]; chunk_tok = [b - a for a, b in S['spans']]
    WN = INF if args.cond == 'full' else (args.M - P if args.cond == 'window' else args.recent)
    t0 = time.time()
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
                base = dict(kind='q', gpu=GPU, redraw=args.redraw, nogroup=args.nogroup, qfile=args.qfile, cond=args.cond, score_kind=args.score, buckets=args.buckets, prompt=args.prompt, align=args.align, M=args.M, id=x['id'], task=x['task'], track=x['track'], video=v, realtime=x['realtime'],
                            nvis=k + 1, full_tokens=full_tok, n_prefix=P, n_recent=nrec)
                reads = []
                if x['id'] in have: continue
                if not only_other:
                    reads.append(('main', None, False, dict(n_store=nst, n_read=len(kind))))
                    if args.cond == 'store':
                        reads.append(('state_reset', None, True, dict(n_store=nst, n_read=len(kind))))
                        pr = torch.cat([pre_i, rec_i])
                        reads.append(('no_store', {li: (cache.layers[li].keys[:, :, pr], cache.layers[li].values[:, :, pr]) for li in FULL}, False, dict(n_store=0, n_read=P + nrec)))
                        reads.append(('no_store_state_reset', {li: (cache.layers[li].keys[:, :, pr], cache.layers[li].values[:, :, pr]) for li in FULL}, True, dict(n_store=0, n_read=P + nrec)))
                        reads.append(('own_state_roundtrip', None, False, dict(n_store=nst, n_read=len(kind)), {i: (r.cpu(), cv.cpu()) for i, (r, cv) in lin_states(cache).items()}))
                donor = None
                if args.cond == 'store' and nst > 0 and prev_store is not None:
                    donor = next((d for d in [prev_store] + fallback if d is not None and d['video'] != v and len(d['score']) >= 0.97 * nst), None)   # at most 3% fewer entries
                if donor is None and args.cond == 'store' and nst > 0 and prev_store is not None:
                    reads.append(('other_store_unmatched', None, False, dict(n_store=nst, n_read=len(kind), matched=0)))
                if donor is not None:
                    so = st_i[torch.argsort(pos[0, st_i], stable=True)]                                   # own store entries in time order
                    nd = min(nst, len(donor['score'])); od = donor['score'].argsort(descending=True)[:nd]
                    od = od[torch.argsort(donor['pos'][0, od], stable=True)]                              # donor entries in time order
                    tgt = so if nd == nst else so[torch.linspace(0, nst - 1, nd).round().long().to(DEV)]; prev = donor
                    kv = {}
                    for j, li in enumerate(FULL):
                        Kd = prev['K'][j][:, :, od].to(DEV); Vd = prev['V'][j][:, :, od].to(DEV)
                        Kd = rerope(Kd, prev['pos'][:, od].to(DEV), pos[:, tgt])
                        Kc, Vc = cache.layers[li].keys, cache.layers[li].values
                        kv[li] = (torch.cat([Kc[:, :, pre_i], Kd, Kc[:, :, rec_i]], 2), torch.cat([Vc[:, :, pre_i], Vd, Vc[:, :, rec_i]], 2))
                    reads.append(('other_store', kv, False, dict(n_store=nd, own_n_store=nst, n_read=P + nd + nrec, donor=prev['video'], matched=int(nd == nst))))
                sd = prev_store if (args.cond == 'store' and prev_store is not None and prev_store['video'] != v) else None   # state donor
                if sd is not None:
                    sdist = float(np.mean([float((sd['lin'][i][0].to(DEV).float() - cache.layers[i].recurrent_states.float()).norm()
                                                 / cache.layers[i].recurrent_states.float().norm().clamp_min(1e-12)) for i in LIN]))
                    se = dict(state_donor=sd['video'], state_rel_dist=round(sdist, 4)); pr2 = torch.cat([pre_i, rec_i])
                    reads.append(('other_state', None, False, dict(n_store=nst, n_read=len(kind), **se), sd['lin']))
                    reads.append(('no_store_other_state', {li: (cache.layers[li].keys[:, :, pr2], cache.layers[li].values[:, :, pr2]) for li in FULL}, False,
                                  dict(n_store=0, n_read=P + nrec, **se), sd['lin']))
                    if nst > 0 and len(sd['score']) >= 0.97 * nst:
                        so = st_i[torch.argsort(pos[0, st_i], stable=True)]
                        nd = min(nst, len(sd['score'])); od = sd['score'].argsort(descending=True)[:nd]
                        od = od[torch.argsort(sd['pos'][0, od], stable=True)]
                        tgt = so if nd == nst else so[torch.linspace(0, nst - 1, nd).round().long().to(DEV)]
                        kv = {}
                        for j, li in enumerate(FULL):
                            Kd = sd['K'][j][:, :, od].to(DEV); Vd = sd['V'][j][:, :, od].to(DEV)
                            Kd = rerope(Kd, sd['pos'][:, od].to(DEV), pos[:, tgt])
                            Kc, Vc = cache.layers[li].keys, cache.layers[li].values
                            kv[li] = (torch.cat([Kc[:, :, pre_i], Kd, Kc[:, :, rec_i]], 2), torch.cat([Vc[:, :, pre_i], Vd, Vc[:, :, rec_i]], 2))
                        reads.append(('other_store_other_state', kv, False, dict(n_store=nd, own_n_store=nst, n_read=P + nd + nrec, donor=sd['video'], matched=int(nd == nst), **se), sd['lin']))
                    else:
                        reads.append(('other_store_other_state_unmatched', None, False, dict(n_store=nst, n_read=len(kind), matched=0, **se)))
                out = []
                for rd in reads:
                    name, kv, zs, extra = rd[:4]; lin = rd[4] if len(rd) > 4 else None
                    if name.endswith('_unmatched'): out.append(dict(base, reading=name, **extra)); continue
                    lg = ask(S, cache, mp, x, kv=kv, zero_state=zs, lin=lin); pred = int(lg.argmax())
                    r = dict(base, reading=name, logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'], correct=int(pred == x['gt']), **extra)
                    r['retention'] = round(r['n_read'] / full_tok, 4); out.append(r)
                out.sort(key=lambda r: r['reading'] == 'main'); wall(out)
        snap = None
        if args.cond == 'store':
            st_i = ((kind == 1) | (kind == 4)).nonzero().squeeze(1)
            snap = dict(video=v, K=[cache.layers[li].keys[:, :, st_i].cpu() for li in FULL], V=[cache.layers[li].values[:, :, st_i].cpu() for li in FULL],
                        pos=pos[:, st_i].cpu(), score=score[st_i].cpu(), lin={i: (r.cpu(), cv.cpu()) for i, (r, cv) in lin_states(cache).items()})   # end-of-video DeltaNet states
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
if args.cond == 'store' and todo and todo[0] > 0 and not os.path.exists(f'{DON}/{todo[0] - 1}.pt'):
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
if args.cond == 'store' and len(vids) > 1:
    have = rows('other_state')
    if not all(x['id'] in have for x in byv[vids[0]]) and load_snap(1) is not None:
        fallback = [None, load_snap(1)]
        Bc, wh = build_cpu(vids[0]); S = build_gpu(Bc)
        run_video(vids[0], S, wh, load_snap(1), only_other=True, have=frozenset(have))
print('ALL_DONE', flush=True)
