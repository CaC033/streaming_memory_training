"""ovo-07 step 1 (ideation round 8, card 3): stream LVBench videos exactly as ovo_stream6.py --cond store --score use --buckets 0
(detail store A: later-use ranking, grouping, global top score; M = 8192, recent 1024, align end, prompt ours) and dump what an
offline low-rank KV codec test needs. The stream logic is copied from ovo_stream6.py (store branch); only read-outs are added and
they use no RNG (the stream's own memc3.queries() calls are unchanged, so the store is the one ovo_stream6 would build with this seed).
Per video (<outdir>/<video>.pt):
  final cache at the question chunk (all LVBench questions are at video end): per full-attention layer K as cached (after k_norm and
    RoPE, bf16), K before RoPE (float32, un-rotated from the cache), V (bf16); per entry kind (0 sink, 1 store representative,
    2 recent window, 4 pending chunk), arrival chunk, eviction chunk (the chunk at which it left the recent window), later-use score,
    group count, 3-D position, is-visual flag.
  queries: for every question, the query vectors (after q_norm and RoPE, query half of q_proj, all 16 heads) of every prompt token at
    every full-attention layer, captured during the scoring pass (memc.answer); logits and prediction of that pass (= 'main' reading).
    For each of the last --nlastq chunks: query vectors of all tokens of the chunk (a chunk has < 128 tokens, so this is the same token
    set as ovo_stream6's nq = 128 sample, taken without randperm).
  covariance increments (<outdir>/<video>_cov.pt): running sums over every token entering the cache (pre-RoPE K and V, per layer and
    KV head; float64 on GPU), saved as increments (count n, mean float64, centred scatter sum (x-mean)(x-mean)^T float32) for the
    template prefix alone (chunks = 0) and then at chunk counts 8, 16, 32, ... (doubling), every --ckpt_every chunks and the last chunk.
    Enough to build one-pass streaming PCA bases at any of these chunk counts offline (combine with Chan's parallel formula).
  <outdir>/<video>.json: small sidecar (question logits / predictions, kind counts) for the check against the ovo-03 run.
--seed_index v:i,...: per-video seed index = the video's position in ovo_stream3/6's own part list, so the random query sample
  (memc3.queries) and hence the store match the ovo-03 run (lvb_main, 6 parts).
"""
import os, sys, json, time, math, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--M', type=int, default=8192)
ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--videos', required=True, help='comma-separated video_rel list; pass as --videos=<list> (ids may start with -)')
ap.add_argument('--outdir', required=True)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--nq', type=int, default=128)
ap.add_argument('--qfile', default='data/lvb_full_stream.jsonl')
ap.add_argument('--ckpt_every', type=int, default=120)
ap.add_argument('--nlastq', type=int, default=4)
ap.add_argument('--seed_index', default='', help='v:i,... seed index per video (ovo-03 part order); default = position in --videos')
args = ap.parse_args()
OD = os.path.abspath(args.outdir); os.makedirs(OD, exist_ok=True)
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc3 import *          # model, proc, lm, LT, fwd, build_gpu, answer, maxpos, CAP, FULL, VTOK, LET, LETTERS, DEV, queries, apply_rotary_pos_emb
from memc3 import _rope
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
torch.manual_seed(args.seed)
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
Q = [json.loads(l) for l in open(f'{B}/{args.qfile}')]
byv = {}
for x in Q: byv.setdefault(x['video_rel'], []).append(x)
def nvis(t): return max(1, int(math.floor(float(t) + 0.5 + 1e-6)))   # = ovo_stream6 --align end
need = {v: max(nvis(x['realtime']) for x in qs) for v, qs in byv.items()}
for x in Q: assert LETTERS[x['gt']] == x['gt_letter'] and len(x['options']) <= len(LETTERS)
vids = args.videos.split(',')
SIDX = {kv.rsplit(':', 1)[0]: int(kv.rsplit(':', 1)[1]) for kv in args.seed_index.split(',') if kv}
assert all(v in byv for v in vids), [v for v in vids if v not in byv]
LIN = [i for i, t in enumerate(LT) if t != 'full_attention']
INF = 10 ** 9
gen = torch.Generator(device=DEV); gen.manual_seed(args.seed)
TXT0 = 'The following is a video stream, shown in time order.'
NKV = model.config.text_config.num_key_value_heads; HD = model.config.text_config.head_dim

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

def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
def lin_states(c): return {i: (c.layers[i].recurrent_states.clone(), c.layers[i].conv_states.clone()) for i in LIN}
def set_lin(c, st):
    for i, (r, cv) in st.items(): c.layers[i].recurrent_states = r.clone(); c.layers[i].conv_states = cv.clone()
def kv_of(c): return {li: (c.layers[li].keys, c.layers[li].values) for li in FULL}
def set_kv(c, kv):
    for li, (k, v) in kv.items(): c.layers[li].keys = k; c.layers[li].values = v

def rot(K, p):
    cos, sin = lm.rotary_emb(torch.zeros(1, K.shape[2], 1, device=K.device, dtype=torch.float32), p.view(3, 1, -1))
    return apply_rotary_pos_emb(K.float(), K.float(), cos, sin)[1]
def unrot(K, p): return rot(K, -p)          # RoPE angle is linear in position: rotating by -p undoes rotation by p
def qall(H, li, pos_ids):
    """query vectors of ALL tokens in H[li] (same computation as memc3.queries, without the random selection)."""
    attn = lm.layers[li].self_attn; h = H[li]; L = h.shape[0]
    q, _ = torch.chunk(attn.q_proj(h).view(L, -1, attn.head_dim * 2), 2, dim=-1)
    q = attn.q_norm(q).transpose(0, 1)[None]
    cos, sin = lm.rotary_emb(h[None], pos_ids); q, _ = _rope(q, q, cos, sin)
    return q[0].to(torch.bfloat16)           # (heads, L, d)

with torch.no_grad():   # self-test: un-rotation inverts rotation (no RNG use after this point outside the stream's own calls)
    _K = torch.randn(1, 4, 50, 256, device=DEV); _p = torch.randint(0, 50000, (3, 50), device=DEV)
    _e = float((rot(unrot(_K, _p), _p) - _K).abs().max()); _e2 = float((unrot(rot(_K, _p), _p) - _K).abs().max())
    print('unrot self-test %.2e %.2e' % (_e, _e2), flush=True); assert _e < 1e-3 and _e2 < 1e-3

def ckpts(nC):
    s = set(range(args.ckpt_every, nC + 1, args.ckpt_every)); d = 8
    while d <= nC: s.add(d); d *= 2
    s.add(nC); return s

def run_video(v, S, wh, vi):
    if SIDX: assert v in SIDX, ('missing --seed_index for', v)
    seed = args.seed * 100003 + (SIDX[v] if SIDX else vi); torch.manual_seed(seed); gen.manual_seed(seed)
    qs = sorted(byv[v], key=lambda x: x['realtime']); at = {}
    for x in qs: at.setdefault(nvis(x['realtime']) - 1, []).append(x)
    nC = len(S['spans']); P = S['P']; ids = S['ids']
    assert set(at) == {nC - 1}, ('expected all questions at the last chunk', sorted(at))
    WN = args.recent; CK = ckpts(nC)
    nL = len(FULL); Sx = torch.zeros(nL, 2, NKV, HD, dtype=torch.float64, device=DEV); Sxx = torch.zeros(nL, 2, NKV, HD, HD, dtype=torch.float64, device=DEV)
    st_ = dict(n=0, prev=(0, torch.zeros_like(Sx), torch.zeros_like(Sxx))); incs = []
    def accum(cache, a_, b_):
        L = b_ - a_; p_ = S['pos'][:, 0, a_:b_]
        for j, li in enumerate(FULL):
            Kp = unrot(cache.layers[li].keys[:, :, -L:], p_)[0].double(); Vv = cache.layers[li].values[0, :, -L:].double()   # (h, L, d)
            for t, X in ((0, Kp), (1, Vv)):
                Sx[j, t] += X.sum(1); Sxx[j, t] += X.transpose(1, 2) @ X
        st_['n'] += L
    def snap_inc(nchunks):
        c0, x0, xx0 = st_['prev']; n_ = st_['n'] - c0; sx_ = Sx - x0; mu_ = sx_ / n_
        M2 = (Sxx - xx0) - mu_[..., :, None] * sx_[..., None, :]          # centred scatter of this increment (float64), saved float32
        incs.append(dict(chunks=nchunks, n=n_, mean=mu_.cpu(), m2=M2.float().cpu()))
        st_['prev'] = (st_['n'], Sx.clone(), Sxx.clone())
    qchunk = {}; out = None
    t0 = time.time()
    with torch.no_grad():
        cache = fwd(S, 0, P, None); accum(cache, 0, P); snap_inc(0)      # prefix kept as its own increment
        kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV); evk = torch.full((P,), -1, dtype=torch.long, device=DEV)
        score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
        pos = S['pos'][:, 0, :P].clone(); isv = torch.zeros(P, dtype=torch.bool, device=DEV); H23 = {}
        for k in range(nC):
            a, b = S['spans'][k]
            CAP['on'] = True; CAP['H'] = {}
            cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
            accum(cache, a, b)
            if (k + 1) in CK: snap_inc(k + 1)
            kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
            evk = torch.cat([evk, torch.full((L,), -1, dtype=torch.long, device=DEV)])
            score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
            use = torch.cat([use, torch.zeros(L, device=DEV)]); pos = torch.cat([pos, S['pos'][:, 0, a:b]], 1); isv = torch.cat([isv, ids[a:b] == VTOK])
            H = CAP['H']; H23[k] = H[23][ids[a:b] == VTOK].clone(); tot = 0
            for li in FULL: tot = tot + att(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys).sum((0, 1))
            use += tot * ((kind == 2) & (chk != k)).float()
            if k >= nC - args.nlastq:            # read-out only; qall uses no RNG
                qchunk[k] = {li: qall(H, li, S['pos'][:, :, a:b]).cpu() for li in FULL}
            # eviction (ovo_stream6 store branch): oldest recent chunks become pending (kind 4), later-use frozen at eviction
            keep = torch.ones(len(kind), dtype=torch.bool, device=DEV)
            while True:
                rec = kind == 2; rchunks = torch.unique(chk[rec])
                if int(rec.sum()) <= WN or len(rchunks) <= 1: break
                kk = int(rchunks.min()); m = rec & (chk == kk)
                kind[m] = 4; score[m] = use[m]; evk[m] = k
            while int(keep.sum()) > args.M and bool((kind == 4).any()):
                kk = int(chk[kind == 4].min()); m = (kind == 4) & (chk == kk)
                mi = m.nonzero().squeeze(1); lv = mi[isv[mi]]; uv = use[lv]; Hk = H23.pop(kk); G = group(Hk)
                kind[m] = 3; keep[mi] = False
                for g in G:
                    r = lv[g[uv[g].argmax()]]; kind[r] = 1; keep[r] = True; cnt[r] = len(g); score[r] = uv[g].sum()
            cap_ = max(0, args.M - P - int((kind == 2).sum()) - int(((kind == 4) & keep).sum())); stm = (kind == 1) & keep
            if int(stm.sum()) > cap_:          # = ovo_stream6 select() with --buckets 0: global top score
                si = stm.nonzero().squeeze(1); km = torch.zeros(len(si), dtype=torch.bool, device=DEV); km[score[si].argsort(descending=True)[:cap_]] = True
                keep[si[~km]] = False
            if not bool(keep.all()):
                ki = keep.nonzero().squeeze(1)
                for li in FULL:
                    Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, ki]; Lr.values = Lr.values[:, :, ki]
                kind, chk, evk, score, cnt, use, pos, isv = kind[ki], chk[ki], evk[ki], score[ki], cnt[ki], use[ki], pos[:, ki], isv[ki]
            assert int(kind.eq(3).sum()) == 0 and cache.layers[FULL[0]].keys.shape[2] == len(kind)
            for kk in [c for c in H23 if not bool(((chk == c) & ((kind == 2) | (kind == 4))).any())]: H23.pop(kk)
            assert len(kind) <= args.M, (len(kind), args.M)
            for x in at.get(k, []):
                mp = maxpos(S, k)
                st = lin_states(cache); orig = kv_of(cache)
                CAP['on'] = True; CAP['H'] = {}
                sq = '\n' + qtext(x) + "\nAnswer with the option's letter from the given choices directly." + S['post']   # same string as memc.answer
                lg = answer(S, cache, mp, qtext(x))[0][:len(x['options'])].float().cpu(); CAP['on'] = False; Hq = CAP['H']; CAP['H'] = {}
                nt = Hq[FULL[0]].shape[0]
                x['_kv'] = {li: (cache.layers[li].keys[0, :, -nt:].cpu(), cache.layers[li].values[0, :, -nt:].cpu()) for li in FULL}   # question's own K/V
                assert cache.layers[FULL[0]].keys.shape[2] == orig[FULL[0]][0].shape[2] + nt
                set_kv(cache, orig); set_lin(cache, st); assert nt == len(proc.tokenizer.encode(sq, add_special_tokens=False)), nt
                pq = (mp + 1 + torch.arange(nt, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
                x['_q'] = {li: qall(Hq, li, pq).cpu() for li in FULL}; x['_lg'] = lg; x['_pos'] = pq[:, 0].cpu()
                a0 = lm.layers[FULL[0]].self_attn; h0 = Hq[FULL[0]]                       # check question positions: recompute own keys
                k0 = a0.k_norm(a0.k_proj(h0).view(nt, -1, a0.head_dim)).transpose(0, 1)[None]
                k0 = rot(k0, pq[:, 0]); e0 = float((k0[0] - x['_kv'][FULL[0]][0].to(DEV).float()).abs().max())
                assert e0 < 0.1 * float(k0.abs().max()) / 8, ('question key positions do not match', e0)
                x['_kpos_err'] = e0
            if k == nC - 1:
                out = dict(video=v, M=args.M, recent=args.recent, P=P, nchunks=nC, wh=list(wh), seed=seed,
                           kind=kind.cpu(), chk=chk.cpu(), evk=evk.cpu(), score=score.cpu(), cnt=cnt.cpu(), pos=pos.cpu(), isv=isv.cpu(),
                           K=[cache.layers[li].keys[0].cpu() for li in FULL],
                           Kpre=[unrot(cache.layers[li].keys, pos)[0].cpu() for li in FULL],
                           V=[cache.layers[li].values[0].cpu() for li in FULL], layers=list(FULL),
                           questions=[dict(id=x['id'], task=x['task'], gt=x['gt'], logits=[round(float(t), 4) for t in x['_lg']], pred=int(x['_lg'].argmax()),
                                           kpos_err=x.pop('_kpos_err'), q=x.pop('_q'), qkv=x.pop('_kv'), qpos=x.pop('_pos'), _l=x.pop('_lg')) for x in qs],
                           qchunk={k_: dict(q=qq, pos=S['pos'][:, 0, S['spans'][k_][0]:S['spans'][k_][1]].cpu()) for k_, qq in qchunk.items()})
                # check: re-rotating the un-rotated K reproduces the cached K
                out['rerot_maxabs'] = max(float((rot(out['Kpre'][j].to(DEV)[None], pos)[0] - cache.layers[li].keys[0].float()).abs().max()) for j, li in enumerate(FULL))
                out['K_absmax'] = max(float(cache.layers[li].keys.abs().max()) for li in FULL)
    for q in out['questions']: q.pop('_l')
    out['cov'] = incs; out['n_tok_stream'] = st_['n']; out['sec_stream'] = round(time.time() - t0, 1)
    out['mem_GB'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    del cache; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return out

print('videos', vids, flush=True)
for vi, v in enumerate(vids):
    f = f'{OD}/{v}.pt'
    if os.path.exists(f): print('skip', v, flush=True); continue
    Bc, wh = build_cpu(v); S = build_gpu(Bc); del Bc
    o = run_video(v, S, wh, vi)
    cov = o.pop('cov'); torch.save(dict(video=v, cov=cov, n_tok_stream=o['n_tok_stream']), f'{OD}/{v}_cov.pt.tmp'); os.replace(f'{OD}/{v}_cov.pt.tmp', f'{OD}/{v}_cov.pt')
    side = dict(video=v, seed=o['seed'], nchunks=o['nchunks'], kinds={int(t): int((o['kind'] == t).sum()) for t in (0, 1, 2, 4)}, sec_stream=o['sec_stream'], mem_GB=o['mem_GB'],
                rerot_maxabs=o['rerot_maxabs'], gpu=torch.cuda.get_device_name(0), questions=[dict(id=q['id'], gt=q['gt'], pred=q['pred'], logits=q['logits']) for q in o['questions']])
    json.dump(side, open(f'{OD}/{v}.json', 'w'))
    torch.save(o, f + '.tmp'); os.replace(f + '.tmp', f)      # main file last: its presence marks the video as done
    print(vi + 1, '/', len(vids), v, 'chunks', o['nchunks'], 'n', len(o['kind']), 'kinds', {int(t): int((o['kind'] == t).sum()) for t in (0, 1, 2, 4)},
          'sec', o['sec_stream'], 'mem', o['mem_GB'], 'rerot %.3g Kabs %.3g' % (o['rerot_maxabs'], o['K_absmax']),
          'acc', round(float(np.mean([q['pred'] == q['gt'] for q in o['questions']])), 3), flush=True)
    del S, o
print('ALL_DONE', flush=True)
