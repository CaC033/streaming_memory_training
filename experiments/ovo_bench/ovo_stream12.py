"""ovo-10 (ideation run 8, card 4 follow-up): ovo-09 with 8-s caption units. Copied from ovo_stream11.py (md5 c3876b8f76660dbd7035372866d8c088);
only the caption set (memory_splice/results/lvb_cap8: one self-caption per 8 s, 1 fps 320x240, lvb_cap8.py) and the variant names change:
  A      store A exactly (ovo_stream6 store main).
  C      control: same hold rule (chunks that leave the window wait until their caption unit has ended) and the same rank transform as X, no caption.
         With 8-s units the recent window (1,024 tokens, 8-9 chunks of 114-123 tokens) still holds the whole unit when the unit ends, so the hold
         should be empty (logged as max_unreleased_pending, expected 0); C - A then measures the rank transform alone.
  X      mixed: per-token score = (rank of frozen later-use + rank of caption attribution) / 2, attribution as in ovo_stream11 (main attr).
  Xnull  smoke check only: does the caption forward and restore of X but scores like C (must reproduce C bitwise).
Units longer than --unit_max seconds are rejected. Videos without a caption file are skipped with SKIP_NOCAP (rerun the part later).
Everything else (stream, later-use draws, grouping, trim, attribution, logged fields) is unchanged from ovo_stream11; its docstring follows.

ovo-09 (ideation run 8, card 4 step 1): self-captions used only as a write-time selection signal, never stored, never read at answer time.
Copied from ovo_stream6.py (md5 22c6425d86df52b8f8d4ddf8de068c12) through the store-only layout of ovo_stream9.py (md5 69ea8196...,
whose 'frozen' variant reproduces ovo_stream6 store A main logits bitwise). Same mainstream setting: frozen Qwen3.5-9B, 2 fps, 1-s chunks,
per-layer budget M = 8192 (sink counts), recent window 1,024, later-use (128 random query tokens per full-attention layer of each new chunk,
softmax over the whole cache, mass added to tokens of earlier chunks still in the recent window, frozen when a token leaves the window),
lazy grouping (layer-23 input cosine > 0.7, representative = member with highest per-token score, group score = summed per-token score),
global top-score trim of the store. --prompt ours --align end as in ovo-03.

Caption units: one self-caption per 16-s span (memory_splice/results/<capdir>/<video>.json, chunk_times in seconds at 1 fps; span [c0, c1)
= stream chunks c0..c1-1, because stream chunk k covers [k, k+1) s). A caption is taken to be available right after chunk c1-1 is streamed
(zero writing latency; real latency is reported separately).
Variants (per video back to back in one process on one GPU, same later-use query draws; rows of a video are written atomically to one file):
  A      store A exactly (ovo_stream6 store main): per-token score = frozen later-use.
  C      control: chunks that leave the window stay whole in the pending region until their caption unit has ended (hold; at most one unit,
         counted in M), per-token score = rank of the frozen later-use among all visual tokens frozen so far in this stream (empirical CDF).
         Same hold and same rank transform as X, no caption.
  Xold / Xhr  mixed: same hold; when unit u ends (after chunk c1-1), its caption ('\\n' + caption text) is forwarded on a fork of the
         stream: KV is masked to sink + long-term memory (store entries and pending chunks of other units) + all tokens of unit u (pending and
         still-recent); the recent-window tokens of other units are hidden. The DeltaNet recurrent/conv states and the KV are restored
         afterwards (nothing is added to the stream). Attribution of a unit token = attention mass from all caption tokens (after the leading
         newline) at the 8 full-attention layers, summed over heads and layers, averaged over caption tokens (attr); a second version weights
         each attention weight by the value-vector norm of that key (attr_v). Per-token score = (rank of frozen later-use + rank of attr) / 2,
         ranks as empirical CDFs over the stream history (later-use: all frozen visual tokens; attr: all attributed visual tokens).
         Old captions: lvb_cap (320x240, 1 fps); high-res: lvb_cap_hr (700-768 tokens per frame pair, 1 fps).
  Xnull  smoke check only: does the caption forward and restore of Xhr but scores like C (must reproduce C bitwise).
Logged per unit (X variants): overlap of the top 10% / 25% visual tokens of the unit by frozen later-use and by attr / attr_v (|both| / k),
Spearman rho, attention shares of the caption on unit / long-term / sink / caption itself, attribution time.
Logged per question (every variant): answer logits (exploratory) and kept visual tokens in the annotated evidence span [ev_a, ev_b)
(chunk k counts if k < ev_b and k + 1 > ev_a): real tokens, store-only tokens, count-expanded tokens, span total.
The attribution step never calls memc3.queries (it uses all caption tokens) and runs inside torch.random.fork_rng, so the global CUDA RNG used
for later-use draws is untouched (checked: hash of the CUDA RNG state at stream end must match across variants).
"""
import os, sys, json, time, math, argparse, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--variants', default='A,C,X')
ap.add_argument('--capdirs', default='c8=lvb_cap8', help='name=folder under memory_splice/results')
ap.add_argument('--unit_max', type=int, default=8)
ap.add_argument('--M', type=int, default=8192)
ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--part', type=int, default=0)
ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--videos', default='', help='comma-separated video_rel list (smoke tests); overrides --part')
ap.add_argument('--vidfile', default='', help='file with one video_rel per line: restrict the part split to these videos')
ap.add_argument('--nvid', type=int, default=0, help='use only the first N lines of --vidfile')
ap.add_argument('--outdir', required=True, help='one file per video: <outdir>/v/<video>.jsonl')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--nq', type=int, default=128)
ap.add_argument('--qfile', default='data/lvb_full_stream.jsonl')
ap.add_argument('--prompt', default='ours', choices=['ours', 'official'])
ap.add_argument('--align', default='end', choices=['chunk', 'end'])
args = ap.parse_args()
VARS = args.variants.split(','); assert all(x in ('A', 'C', 'X', 'Xnull') for x in VARS) and len(set(VARS)) == len(VARS)
OD = os.path.abspath(args.outdir); VD = f'{OD}/v'; os.makedirs(VD, exist_ok=True)
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc3 import *          # model, proc, lm, LT, fwd, build_gpu, answer, maxpos, CAP, FULL, VTOK, LET, LETTERS, DEV, queries, apply_rotary_pos_emb
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
torch.manual_seed(args.seed)
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
MS = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results'
CAPD = dict(kv.split('=') for kv in args.capdirs.split(','))
Q = [json.loads(l) for l in open(f'{B}/{args.qfile}')]
byv = {}
for x in Q: byv.setdefault(x['video_rel'], []).append(x)
def nvis(t):
    if args.align == 'end': return max(1, int(math.floor(float(t) + 0.5 + 1e-6)))
    return max(1, int(math.floor(float(t) + 1e-6)))
need = {v: max(nvis(x['realtime']) for x in qs) for v, qs in byv.items()}
for x in Q: assert LETTERS[x['gt']] == x['gt_letter'] and len(x['options']) <= len(LETTERS)
if args.videos:
    assert 'smoke' in OD, 'smoke runs (--videos) must write under a smoke path'
    vids = args.videos.split(','); ALLV = list(vids)
else:
    assert args.vidfile, '--vidfile required without --videos'
    keepl = [l.strip() for l in open(args.vidfile) if l.strip()]
    if args.nvid: keepl = keepl[:args.nvid]
    keepv = set(keepl); need = {v: n for v, n in need.items() if v in keepv}; assert len(need) == len(keepv), 'video missing from qfile'
    order = sorted(need, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
    for v in order:
        j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
    vids = assign[args.part]; ALLV = order
vids = sorted(vids, key=lambda v: (-need[v], v))
LIN = [i for i, t in enumerate(LT) if t != 'full_attention']
INF = 10 ** 9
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
    times = [k + d for k in range(nC) for d in (0.0, 0.5)]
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

BR = "\nQuestion: {}\nOptions:\n{}\n\nRespond only with the letter corresponding to your chosen option (e.g., A, B, C). \nDo not include any additional text or explanation in your response.\n"
def qofficial(x): return BR.format(x['question'], '; '.join(f'{chr(65 + i)}. {o}' for i, o in enumerate(x['options'])) + ';')
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
def lin_states(c): return {i: (c.layers[i].recurrent_states.clone(), c.layers[i].conv_states.clone()) for i in LIN}
def set_lin(c, st):
    for i, (r, cv) in st.items(): c.layers[i].recurrent_states = r.clone(); c.layers[i].conv_states = cv.clone()
def kv_of(c): return {li: (c.layers[li].keys, c.layers[li].values) for li in FULL}
def set_kv(c, kv):
    for li, (k, v) in kv.items(): c.layers[li].keys = k; c.layers[li].values = v

def ask(S, c, mp, x):
    """score one question on cache c as streamed; cache and DeltaNet state restored afterwards (same as ovo_stream6 ask with kv=None)."""
    st = lin_states(c); orig = kv_of(c)
    if args.prompt == 'ours': lg = answer(S, c, mp, qtext(x))[0][:len(x['options'])].float().cpu()
    else:
        sid = torch.tensor(proc.tokenizer.encode(qofficial(x) + S['post'], add_special_tokens=False), device=DEV)
        e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        h = lm(inputs_embeds=e, position_ids=p, past_key_values=c, use_cache=True).last_hidden_state[:, -1]; g = model.lm_head(h)[0].float()
        lg = torch.stack([torch.logsumexp(g[LET[L]], 0) for L in LETTERS])[:len(x['options'])].cpu()
    set_kv(c, orig); set_lin(c, st)
    return lg

def qall(H, li, pos_ids):
    """q for ALL tokens of the captured forward at full-attention layer li (post q_norm and RoPE); same maths as memc3.queries, no sampling."""
    attn = lm.layers[li].self_attn; h = H[li]; L = h.shape[0]
    q, _ = torch.chunk(attn.q_proj(h).view(L, -1, attn.head_dim * 2), 2, dim=-1)
    q = attn.q_norm(q).transpose(0, 1)[None]
    cos, sin = lm.rotary_emb(h[None], pos_ids); q, _ = apply_rotary_pos_emb(q, q, cos, sin)
    return q

def attribute(S, cache, k, sub, text):
    """Forward '\\n' + text on a fork of the stream whose KV is masked to index set sub; return per-sub-key attention mass of the caption tokens
    (summed over heads and the 8 full-attention layers, averaged over caption tokens), the value-norm weighted version, the caption self mass,
    and the number of caption query tokens. KV and DeltaNet states are restored; the global RNG is forked."""
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        st = lin_states(cache); orig = kv_of(cache)
        set_kv(cache, {li: (orig[li][0][:, :, sub], orig[li][1][:, :, sub]) for li in FULL})
        ids_ = proc.tokenizer.encode('\n' + text.strip(), add_special_tokens=False); assert ids_[0] == NLTOK, 'leading newline merged with caption text'
        sid = torch.tensor(ids_, device=DEV); Lc = len(sid); ns = len(sub)
        p = (maxpos(S, k) + 1 + torch.arange(Lc, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        CAP['on'] = True; CAP['H'] = {}
        lm(inputs_embeds=model.get_input_embeddings()(sid[None]), position_ids=p, past_key_values=cache, use_cache=True)
        CAP['on'] = False; H = CAP['H']; CAP['H'] = {}
        nl = 1 if Lc > 1 else 0                                  # skip the leading newline token as a query
        msk = torch.arange(Lc, device=DEV)[None, :] > torch.arange(nl, Lc, device=DEV)[:, None]   # caption-to-caption causal mask
        m = torch.zeros(ns, device=DEV); mv = torch.zeros(ns, device=DEV); selfm = 0.0
        for li in FULL:
            q = qall(H, li, p)[:, :, nl:]; Kc = cache.layers[li].keys; Vc = cache.layers[li].values
            assert Kc.shape[2] == ns + Lc
            rep = q.shape[1] // Kc.shape[1]
            lg = q.float() @ Kc.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(q.shape[-1])
            lg[..., ns:] = lg[..., ns:].masked_fill(msk, float('-inf'))
            a = torch.softmax(lg, -1)[0]                            # (heads, nq, ns + Lc)
            m += a[..., :ns].sum((0, 1)); selfm += float(a[..., ns:].sum())
            vn = Vc[0, :, :ns].float().norm(dim=-1).repeat_interleave(rep, 0)   # (heads, ns)
            mv += (a[..., :ns] * vn[:, None, :]).sum((0, 1))
            del lg, a
        nqt = Lc - nl
        set_kv(cache, orig); set_lin(cache, st)
    return m / nqt, mv / nqt, selfm / nqt, nqt

NLTOK = proc.tokenizer.encode('\n', add_special_tokens=False); assert len(NLTOK) == 1; NLTOK = NLTOK[0]
def load_caps(v):
    out = {}
    for name, d in CAPD.items():
        r = json.load(open(f'{MS}/{d}/{v}.json')); ct_ = [(int(round(a)), int(round(b))) for a, b in r['chunk_times']]
        assert len(r['captions']) == len(ct_), 'captions / chunk_times length mismatch'
        out[name] = (ct_, r['captions'])
    ct = out[next(iter(out))][0]
    for name in out: assert out[name][0] == ct, 'caption units differ between caption sets'
    assert all(0 < b - a <= args.unit_max for a, b in ct), ('caption unit longer than unit_max', v)
    return out, ct

def cdf(sorted_hist, x):
    return torch.searchsorted(sorted_hist, x.contiguous(), right=True).float() / max(1, len(sorted_hist))

def rank_rho(a, b):
    ra = a.argsort().argsort().float(); rb = b.argsort().argsort().float(); ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp_min(1e-12))

JOB = os.environ.get('SLURM_JOB_ID', '') + ('_' + os.environ['SLURM_ARRAY_TASK_ID'] if os.environ.get('SLURM_ARRAY_TASK_ID') else '')
GPU = torch.cuda.get_device_name(0)

def select(si, ch, sc, cap):
    keepm = torch.zeros(len(si), dtype=torch.bool, device=DEV)
    keepm[sc.argsort(descending=True)[:cap]] = True; return keepm

def run_video(v, S, wh, var, keepvc, caps, units, rows):
    seed = args.seed * 100003 + ALLV.index(v); torch.manual_seed(seed)   # same query draws for every variant
    qs = sorted(byv[v], key=lambda x: x['realtime']); at = {}
    for x in qs: at.setdefault(nvis(x['realtime']) - 1, []).append(x)
    nC = len(S['spans']); P = S['P']; ids = S['ids']
    vis_tok = [int((ids[a:b] == VTOK).sum()) for a, b in S['spans']]; chunk_tok = [b - a for a, b in S['spans']]
    WN = args.recent; HOLD = var != 'A'; CAPX = {'X': 'c8', 'Xnull': 'c8'}.get(var); MIX = var == 'X'
    uoc = torch.full((nC,), -1, dtype=torch.long, device=DEV)           # caption unit of each stream chunk (-1: not covered)
    uend = {}
    for u, (c0, c1) in enumerate(units):
        if c0 < nC: uoc[c0:min(c1, nC)] = u
        if c1 - 1 < nC: uend[c1 - 1] = u
    t0 = time.time(); t_attr = 0.0; n_attr = 0; ubuf = {}; n_unit_incomplete = 0; maxhold = 0
    with torch.no_grad():
        cache = fwd(S, 0, P, None)
        kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
        score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
        pos = S['pos'][:, 0, :P].clone(); isv = torch.zeros(P, dtype=torch.bool, device=DEV); H23 = {}; ngroups = []; nvt = []
        rel = torch.zeros(P, dtype=torch.bool, device=DEV); scd = torch.zeros(P, dtype=torch.bool, device=DEV)   # unit ended / per-token score set
        tval = torch.zeros(P, device=DEV); attr = torch.full((P,), float('nan'), device=DEV); attrv = torch.full((P,), float('nan'), device=DEV)
        hu = torch.zeros(0, device=DEV); ha = torch.zeros(0, device=DEV)    # sorted histories (frozen later-use, attribution) of visual tokens
        for k in range(nC):
            a, b = S['spans'][k]
            CAP['on'] = True; CAP['H'] = {}
            cache = fwd(S, a, b, cache, [k]); CAP['on'] = False
            if not keepvc: S['VC'].pop(k, None)
            L = b - a
            kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
            score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
            use = torch.cat([use, torch.zeros(L, device=DEV)]); pos = torch.cat([pos, S['pos'][:, 0, a:b]], 1); isv = torch.cat([isv, ids[a:b] == VTOK])
            rel = torch.cat([rel, torch.full((L,), bool(uoc[k] < 0), dtype=torch.bool, device=DEV)]); scd = torch.cat([scd, torch.zeros(L, dtype=torch.bool, device=DEV)])
            tval = torch.cat([tval, torch.zeros(L, device=DEV)]); attr = torch.cat([attr, torch.full((L,), float('nan'), device=DEV)])
            attrv = torch.cat([attrv, torch.full((L,), float('nan'), device=DEV)])
            H = CAP['H']; H23[k] = H[23][ids[a:b] == VTOK].clone(); tot = 0
            for li in FULL: tot = tot + att(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys).sum((0, 1))
            use += tot * ((kind == 2) & (chk != k)).float()
            # eviction: oldest recent chunks leave the recent region until it fits; later-use frozen here
            keep = torch.ones(len(kind), dtype=torch.bool, device=DEV)
            while True:
                rec = kind == 2; rchunks = torch.unique(chk[rec])
                if int(rec.sum()) <= WN or len(rchunks) <= 1: break
                kk = int(rchunks.min()); m = rec & (chk == kk)
                kind[m] = 4; score[m] = use[m]
                if HOLD:
                    mv_ = m & isv; hu = torch.sort(torch.cat([hu, use[mv_]])).values
            # caption unit ending at this chunk: attribution (X) and release of its chunks (all hold variants)
            if HOLD and k in uend:
                u = uend[k]; c0, c1 = units[u]; inu = (chk >= c0) & (chk < c1)
                if CAPX is not None:
                    torch.cuda.synchronize(); ta = time.time()
                    sub_m = (kind == 0) | (kind == 1) | ((kind == 4) & ~inu) | inu        # hide recent tokens of other units
                    sub = sub_m.nonzero().squeeze(1)
                    mm, mmv, selfm, nqt = attribute(S, cache, k, sub, caps[CAPX][1][u])
                    pos_in = torch.full((len(kind),), -1, dtype=torch.long, device=DEV); pos_in[sub] = torch.arange(len(sub), device=DEV)
                    ui = inu.nonzero().squeeze(1); attr[ui] = mm[pos_in[ui]]; attrv[ui] = mmv[pos_in[ui]]
                    ltm = ((kind == 1) | ((kind == 4) & ~inu))[sub]; snk = (kind == 0)[sub]
                    tm = float(mm.sum()) + selfm
                    ubuf[u] = dict(share_unit=float(mm[pos_in[ui]].sum()) / tm, share_long=float(mm[ltm].sum()) / tm, share_sink=float(mm[snk].sum()) / tm,
                                   share_self=selfm / tm, nq=nqt, n_long=int(ltm.sum()), n_unit=len(ui), chunks={})
                    uv_ = ui[isv[ui]]; ha = torch.sort(torch.cat([ha, attr[uv_]])).values
                    torch.cuda.synchronize(); t_attr += time.time() - ta; n_attr += 1
                rel |= inu
            if HOLD:   # per-token score for released pending tokens (frozen later-use and, for X, attribution available)
                nm = (kind == 4) & rel & ~scd
                if bool(nm.any()):
                    ni = nm.nonzero().squeeze(1); ru = cdf(hu, use[ni])
                    if MIX:
                        ra = torch.where(torch.isnan(attr[ni]), torch.full_like(ru, 0.5), cdf(ha, torch.nan_to_num(attr[ni], nan=0.0)))
                        tval[ni] = 0.5 * (ru + ra)
                    else: tval[ni] = ru
                    scd[ni] = True
                    if CAPX is not None:   # overlap bookkeeping: per unit, frozen later-use and attribution of its visual tokens
                        for kk in torch.unique(chk[ni]).tolist():
                            u = int(uoc[kk]); vm = (chk == kk) & isv
                            if u >= 0 and u in ubuf: ubuf[u]['chunks'][kk] = (use[vm].clone(), attr[vm].clone(), attrv[vm].clone())
                        for u in [u for u in ubuf if len(ubuf[u]['chunks']) == units[u][1] - units[u][0]]:
                            d = ubuf.pop(u); ch_ = d.pop('chunks'); U = torch.cat([ch_[c][0] for c in sorted(ch_)]); A_ = torch.cat([ch_[c][1] for c in sorted(ch_)])
                            AV = torch.cat([ch_[c][2] for c in sorted(ch_)]); n = len(U); r_ = dict(kind='unit', variant=var, video=v, unit=u, n_vis=n, **d)
                            for f in (0.10, 0.25):
                                kq = max(1, int(round(f * n))); tu = set(U.argsort(descending=True)[:kq].tolist())
                                r_[f'ov{int(f * 100)}'] = len(tu & set(A_.argsort(descending=True)[:kq].tolist())) / kq
                                r_[f'ov{int(f * 100)}v'] = len(tu & set(AV.argsort(descending=True)[:kq].tolist())) / kq
                                r_[f'ov{int(f * 100)}va'] = len(set(A_.argsort(descending=True)[:kq].tolist()) & set(AV.argsort(descending=True)[:kq].tolist())) / kq
                            r_['rho'] = rank_rho(U, A_); r_['rho_v'] = rank_rho(U, AV)
                            r_['attr_cv'] = float(A_.std() / A_.mean().clamp_min(1e-12)); r_['use_cv'] = float(U.std() / U.mean().clamp_min(1e-12))
                            rows.append(r_)
                maxhold = max(maxhold, int(((kind == 4) & ~scd).sum()))
            grp_ok = (kind == 4) & scd if HOLD else (kind == 4)
            while int(keep.sum()) > args.M and bool(grp_ok.any()):
                kk = int(chk[grp_ok].min()); m = (kind == 4) & (chk == kk)
                mi = m.nonzero().squeeze(1); lv = mi[isv[mi]]; uv = tval[lv] if HOLD else use[lv]; Hk = H23.pop(kk); G = group(Hk); ngroups.append(len(G)); nvt.append(len(lv))
                kind[m] = 3; keep[mi] = False; grp_ok = grp_ok & ~m
                for g in G:
                    r = lv[g[uv[g].argmax()]]; kind[r] = 1; keep[r] = True; cnt[r] = len(g)
                    score[r] = uv[g].sum()
            cap_ = max(0, args.M - P - int((kind == 2).sum()) - int(((kind == 4) & keep).sum())); st_ = (kind == 1) & keep
            if int(st_.sum()) > cap_:
                si = st_.nonzero().squeeze(1)
                keep[si[~select(si, chk[si], score[si], cap_)]] = False
            if not bool(keep.all()):
                ki = keep.nonzero().squeeze(1)
                for li in FULL:
                    Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, ki]; Lr.values = Lr.values[:, :, ki]
                kind, chk, score, cnt, use, pos, isv = kind[ki], chk[ki], score[ki], cnt[ki], use[ki], pos[:, ki], isv[ki]
                rel, scd, tval, attr, attrv = rel[ki], scd[ki], tval[ki], attr[ki], attrv[ki]
            assert int(kind.eq(3).sum()) == 0 and cache.layers[FULL[0]].keys.shape[2] == len(kind)
            for kk in [c for c in H23 if not bool(((chk == c) & ((kind == 2) | (kind == 4))).any())]: H23.pop(kk)
            assert len(kind) <= args.M, (len(kind), args.M)
            for x in at.get(k, []):
                mp = maxpos(S, k); full_tok = P + sum(chunk_tok[:k + 1])
                ist = (kind == 1) | (kind == 4); nst = int(ist.sum()); nrec = int((kind == 2).sum())
                lg = ask(S, cache, mp, x); pred = int(lg.argmax())
                noev = x['ev_a'] is None or x['ev_b'] is None   # 2 LVBench questions have no evidence span: answered, evidence fields None
                ea, eb = (0.0, 0.0) if noev else (float(x['ev_a']), float(x['ev_b'])); evm = isv & (chk >= 0) & (chk.float() < eb) & ((chk + 1).float() > ea)
                ks = [kk for kk in range(k + 1) if kk < eb and kk + 1 > ea]
                rows.append(dict(kind='q', reading=var, variant=var, qfile=args.qfile, prompt=args.prompt, align=args.align, M=args.M, id=x['id'], task=x['task'],
                                 video=v, realtime=x['realtime'], ev_a=x['ev_a'], ev_b=x['ev_b'], nvis=k + 1, full_tokens=full_tok, n_prefix=P, n_recent=nrec, n_store=nst,
                                 n_read=len(kind), ev_kept=None if noev else int(evm.sum()), ev_kept_store=None if noev else int((evm & ist).sum()),
                                 ev_kept_exp=None if noev else int(cnt[evm].sum()), ev_total=None if noev else int(sum(vis_tok[kk] for kk in ks)), logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'],
                                 correct=int(pred == x['gt']), gpu=GPU, job=JOB, seed=seed))
        st_i = ((kind == 1) | (kind == 4)).nonzero().squeeze(1); sv = st_i[isv[st_i]]
        dec = torch.bincount((chk[sv] * 10 // nC).clamp(0, 9), minlength=10).tolist() if len(sv) else None
        n_unit_incomplete = len(ubuf)
    t1 = time.time()
    if not all(98 <= t <= 112 for t in vis_tok): print('WARN visual tokens per chunk outside 98-112', v, min(vis_tok), max(vis_tok), flush=True)
    rows.append(dict(kind='video', script='ovo_stream12', variant=var, M=args.M, video=v, chunks=nC, wh=list(wh), P=P, vis_tok_mean=float(np.mean(vis_tok)), chunk_tok_mean=float(np.mean(chunk_tok)),
                     sec_stream=round(t1 - t0, 1), sec_per_chunk=round((t1 - t0) / nC, 4), sec_attr=round(t_attr, 2), n_attr=n_attr, sec_attr_per_video_s=round(t_attr / nC, 5),
                     mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, seed=seed, keepvc=int(keepvc), max_unreleased_pending=maxhold,
                     n_units=len(units), n_unit_incomplete=n_unit_incomplete, store_vis_by_decile=dec, caption_cover=round(min(units[-1][1], nC) / nC, 4),
                     rng_end=hashlib.md5(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()[:12],
                     groups_per_chunk_mean=float(np.mean(ngroups)) if ngroups else None))
    del cache; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

def vfile(v): return f'{VD}/{v}.jsonl'
todo = [v for v in vids if not os.path.exists(vfile(v))]
print('variants', VARS, 'M', args.M, 'videos', len(vids), 'todo', len(todo), 'gpu', GPU, flush=True)
ex = ThreadPoolExecutor(1); fut = {}
def prefetch(j):
    if j < len(todo) and todo[j] not in fut: fut[todo[j]] = ex.submit(build_cpu, todo[j])
prefetch(0)
for j, v in enumerate(todo):
    Bc, wh = fut.pop(v).result(); prefetch(j + 1)
    if not all(os.path.exists(f'{MS}/{d}/{v}.json') for d in CAPD.values()):
        print('SKIP_NOCAP', v, flush=True); del Bc; continue
    S = build_gpu(Bc); del Bc
    caps, units = load_caps(v)
    assert all(units[i][1] == units[i + 1][0] for i in range(len(units) - 1)) and units[0][0] == 0, 'caption units not contiguous from 0'
    cov_ = min(units[-1][1], len(S['spans'])) / len(S['spans']); assert cov_ >= 0.95, ('caption coverage', v, cov_)
    vc_ok = int((S['ids'] == VTOK).sum()) * 4096 * 2 < 10e9
    rows = []
    for n_, var in enumerate(VARS):
        run_video(v, S, wh, var, keepvc=vc_ok and (n_ < len(VARS) - 1), caps=caps, units=units, rows=rows)
        print(j + 1, '/', len(todo), v, var, 'chunks', len(S['spans']), flush=True)
    rows.append(dict(kind='vdone', video=v, variants=VARS, gpu=GPU, job=JOB))
    with open(vfile(v) + '.tmp', 'w') as fh: fh.write(''.join(json.dumps(r) + '\n' for r in rows))
    os.replace(vfile(v) + '.tmp', vfile(v))
    del S
print('ALL_DONE', flush=True)
