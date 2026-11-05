"""ovo-06 (ideation run 8: card 1 step 0 + card 2 step 0). Copied from ovo_stream6.py (md5 22c6425d86df52b8f8d4ddf8de068c12); only the
store path (--cond store --score use --buckets 0, grouping on) is kept, and only the 'main' reading (as streamed) is answered.
Same mainstream setting: frozen Qwen3.5-9B, 2 fps, 1-s chunks, per-layer budget M (sink counts), recent window 1,024, lazy grouping
(layer-23 input cosine > 0.7, representative = member with highest later-use, group score = summed later-use), global top-score trim.
Variants (one stream each; per video they run back to back in the same process on the same GPU and draw the same random query tokens):
  frozen  = store A of ovo_stream6: later-use is added only while a token is in the recent window and is frozen when it leaves.
  age     later-use keeps accumulating while the token is anywhere in the cache (pending or stored); a representative's score = its group's
          accumulated later-use at grouping time + the representative's own later-use afterwards. Trim ranks by score / chunks since entry.
  decay   same accumulation, but every accumulator is multiplied by 2^(-1/halflife) at every 1-s chunk (half-life --halflife s); trim ranks
          by the decayed score.
Logging (bookkeeping only, on the frozen stream, videos listed in --logvids; nothing is added to the model's cache or forward pass):
  shadows       about --nshadow (cap) randomly sampled evicted visual tokens per video (Bernoulli p = nshadow / expected evictions, own RNG);
                their keys at all 8 full-attention layers are kept outside the model. Each chunk the same random queries used for later-use
                are softmaxed jointly over cache + shadows; shadow mass is accumulated. Per token: 9-s score (= frozen later-use at window
                exit), post-window accumulation (cache mass while still cached, then shadow mass) at 60 / 300 / 1200 s after window exit.
  fingerprints  one signature per evicted group (representative trimmed from the store): per layer, mean of the member keys over members
                and KV heads, computed at grouping time. FIFO table <= --fpcap. Joint softmax over cache + fingerprints (separately from
                the shadows); per chunk: hit mass by time since eviction and by store dwell time, mass on store / recent / sink.
Any extra computation reuses the query tensors already drawn (no extra draws on the global RNG); shadow sampling uses numpy: exactly
--nshadow eviction ordinals are drawn without replacement from range(visual tokens - M), a lower bound on the evictions of a video.
Fingerprints carry fresh = 1 when the group was trimmed in the same step it was formed (never survived a step in the long-term store).
Every row carries the GPU name and SLURM job id; the video row carries a hash of the CUDA RNG state at stream end (must match across
variants of a video).
"""
import os, sys, json, time, math, argparse, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--variants', default='frozen,age,decay')
ap.add_argument('--halflife', type=float, default=300.0, help='decay variant: half-life in seconds (= chunks)')
ap.add_argument('--M', type=int, default=8192)
ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--part', type=int, default=0)
ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--videos', default='', help='comma-separated video_rel list (smoke tests); overrides --part')
ap.add_argument('--vidfile', default='', help='file with one video_rel per line: restrict the part split to these videos')
ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--nq', type=int, default=128)
ap.add_argument('--qfile', default='data/lvb_full_stream.jsonl')
ap.add_argument('--prompt', default='ours', choices=['ours', 'official'])
ap.add_argument('--align', default='end', choices=['chunk', 'end'], help='chunk: chunk k (frames k, k+0.5 s) seen if k+1 <= t; end: seen if its last frame k+0.5 <= t')
ap.add_argument('--logvids', default='', help='file with video_rel per line: log shadows + fingerprints on the frozen stream of these videos')
ap.add_argument('--logdir', default='', help='default: <out dir>/log')
ap.add_argument('--nshadow', type=int, default=2048)
ap.add_argument('--fpcap', type=int, default=8192)
args = ap.parse_args()
VARS = args.variants.split(','); assert all(x in ('frozen', 'age', 'decay') for x in VARS) and len(set(VARS)) == len(VARS)
OUT = os.path.abspath(args.out); OD = os.path.dirname(OUT); os.makedirs(OD, exist_ok=True)
LOGD = os.path.abspath(args.logdir) if args.logdir else f'{OD}/log'; os.makedirs(LOGD, exist_ok=True)
LOGV = set(l.strip() for l in open(args.logvids) if l.strip()) if args.logvids else set()
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc3 import *          # model, proc, lm, LT, fwd, build_gpu, answer, maxpos, CAP, FULL, VTOK, LET, LETTERS, DEV, queries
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
vids = sorted(vids, key=lambda v: (-need[v], v))   # longest first (same order rule as ovo_stream6)
LIN = [i for i, t in enumerate(LT) if t != 'full_attention']
INF = 10 ** 9
gen = torch.Generator(device=DEV); gen.manual_seed(args.seed)
TXT0 = 'The following is a video stream, shown in time order.'
GAMMA = 0.5 ** (1.0 / args.halflife)
MS_T = (60, 300, 1200)                                   # post-window milestones (s = chunks)
AGE_E = [0, 10, 60, 300, 1200, INF]                      # fingerprint time since eviction bins (s)
DWL_E = [0, 10, 60, 300, INF]                            # fingerprint store dwell bins (s from window exit to eviction)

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

def rows_done():
    out = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try: r = json.loads(l)
            except Exception: continue          # truncated last line after a kill
            if r.get('kind') == 'q': out.add((r['reading'], r['id']))
    return out
if os.path.exists(OUT) and os.path.getsize(OUT) > 0:   # a kill can leave a torn last line: cut back to the last newline before appending
    with open(OUT, 'rb+') as fh:
        data = fh.read()
        if not data.endswith(b'\n'): fh.truncate(data.rfind(b'\n') + 1); print('truncated torn last line of', OUT, flush=True)
DONE = rows_done(); fo = open(OUT, 'a')
JOB = os.environ.get('SLURM_JOB_ID', '') + ('_' + os.environ['SLURM_ARRAY_TASK_ID'] if os.environ.get('SLURM_ARRAY_TASK_ID') else '')
GPU = torch.cuda.get_device_name(0)
def w(r): fo.write(json.dumps(r) + '\n'); fo.flush()
def logf(v): return f'{LOGD}/{v}.pt'

def select(si, ch, sc, cap):
    """boolean mask over candidates si: keep cap entries by global top score (ovo_stream6 select with buckets=0)."""
    keepm = torch.zeros(len(si), dtype=torch.bool, device=DEV)
    keepm[sc.argsort(descending=True)[:cap]] = True; return keepm

def lse_split(lc, lx):
    """joint softmax over [cache | extra] logits (1, h, n, *); returns summed mass per cache key and per extra key (over heads, queries)."""
    z = torch.logsumexp(torch.cat([lc, lx], -1), -1, keepdim=True)
    return torch.exp(lc - z).sum((0, 1, 2)), torch.exp(lx - z).sum((0, 1, 2))

def run_video(v, S, wh, var, LOG, keepvc):
    seed = args.seed * 100003 + vids.index(v); torch.manual_seed(seed); gen.manual_seed(seed)   # same query draws for every variant
    qs = sorted(byv[v], key=lambda x: x['realtime']); at = {}
    for x in qs: at.setdefault(nvis(x['realtime']) - 1, []).append(x)
    nC = len(S['spans']); P = S['P']; ids = S['ids']
    vis_tok = [int((ids[a:b] == VTOK).sum()) for a, b in S['spans']]; chunk_tok = [b - a for a, b in S['spans']]
    WN = args.recent
    t0 = time.time()
    with torch.no_grad():
        cache = fwd(S, 0, P, None)
        kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
        score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
        pos = S['pos'][:, 0, :P].clone(); isv = torch.zeros(P, dtype=torch.bool, device=DEV); H23 = {}; ngroups = []; nvt = []
        if LOG:
            nL = len(FULL); hd = cache.layers[FULL[0]].keys.shape[-1]
            exk = torch.full((P,), -1, dtype=torch.long, device=DEV); upost = torch.zeros(P, device=DEV)
            msv = torch.full((P, 3), float('nan'), device=DEV); sig = torch.zeros(P, nL, hd, dtype=torch.bfloat16, device=DEV)
            nvis_all = int((ids == VTOK).sum()); nub = max(1, nvis_all - args.M); rng = np.random.RandomState(seed)
            target = np.sort(rng.choice(nub, min(args.nshadow, nub), replace=False)); n_ev = 0; p_sh = len(target) / nub
            gk = torch.full((P,), -1, dtype=torch.long, device=DEV)
            SK = [torch.zeros(1, cache.layers[li].keys.shape[1], 0, hd, dtype=torch.bfloat16, device=DEV) for li in FULL]
            sh = dict(s9=torch.zeros(0, device=DEV), chk=torch.zeros(0, dtype=torch.long, device=DEV), exk=torch.zeros(0, dtype=torch.long, device=DEV),
                      evk=torch.zeros(0, dtype=torch.long, device=DEV), up=torch.zeros(0, device=DEV), ms=torch.zeros(0, 3, device=DEV),
                      grep=torch.zeros(0, dtype=torch.bool, device=DEV))
            FP = torch.zeros(0, nL, hd, dtype=torch.bfloat16, device=DEV)
            fp = dict(evk=torch.zeros(0, dtype=torch.long, device=DEV), exk=torch.zeros(0, dtype=torch.long, device=DEV), fresh=torch.zeros(0, dtype=torch.bool, device=DEV),
                      cnt=torch.zeros(0, dtype=torch.long, device=DEV), chk=torch.zeros(0, dtype=torch.long, device=DEV), hit=torch.zeros(0, device=DEV))
            fp_done = []; per = []
        for k in range(nC):
            a, b = S['spans'][k]
            CAP['on'] = True; CAP['H'] = {}
            cache = fwd(S, a, b, cache, [k]); CAP['on'] = False
            if not keepvc: S['VC'].pop(k, None)
            L = b - a
            kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
            score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
            use = torch.cat([use, torch.zeros(L, device=DEV)]); pos = torch.cat([pos, S['pos'][:, 0, a:b]], 1); isv = torch.cat([isv, ids[a:b] == VTOK])
            if LOG:
                exk = torch.cat([exk, torch.full((L,), -1, dtype=torch.long, device=DEV)]); upost = torch.cat([upost, torch.zeros(L, device=DEV)])
                msv = torch.cat([msv, torch.full((L, 3), float('nan'), device=DEV)]); sig = torch.cat([sig, torch.zeros(L, nL, hd, dtype=torch.bfloat16, device=DEV)])
                gk = torch.cat([gk, torch.full((L,), -1, dtype=torch.long, device=DEV)])
                mc_sh = 0; m_sh = 0; mc_fp = 0; m_fp = 0
            H = CAP['H']; H23[k] = H[23][ids[a:b] == VTOK].clone(); tot = 0
            for j, li in enumerate(FULL):
                qv = queries(H, li, S['pos'][:, :, a:b], n=args.nq); Kc = cache.layers[li].keys
                tot = tot + att(qv, Kc).sum((0, 1))
                if LOG:   # bookkeeping only: same query tensor, joint softmax with keys kept outside the model
                    rep = qv.shape[1] // Kc.shape[1]; sc_ = 1.0 / math.sqrt(qv.shape[-1]); qf = qv.float()
                    lc = qf @ Kc.repeat_interleave(rep, 1).float().transpose(-1, -2) * sc_
                    ls = qf @ SK[j].repeat_interleave(rep, 1).float().transpose(-1, -2) * sc_
                    a1, a2 = lse_split(lc, ls); mc_sh = mc_sh + a1; m_sh = m_sh + a2
                    lf = (qf @ FP[:, j].float().T * sc_)            # (1, h, n, Nf): one signature per layer, shared by all heads
                    a1, a2 = lse_split(lc, lf); mc_fp = mc_fp + a1; m_fp = m_fp + a2
                    del lc, ls, lf
            if var == 'frozen': use += tot * ((kind == 2) & (chk != k)).float()
            else:
                if var == 'decay': use *= GAMMA; score *= GAMMA
                use += tot * ((kind != 0) & (chk != k)).float()
                score += tot * (kind == 1).float()           # stored representatives keep collecting their own later-use
            if LOG:
                exm = exk >= 0; upost += mc_sh * exm.float(); dd = k - exk
                for jj, T in enumerate(MS_T):
                    mm = exm & (dd == T); msv[mm, jj] = upost[mm]
                if len(sh['s9']):
                    sh['up'] += m_sh; dd = k - sh['exk']
                    for jj, T in enumerate(MS_T):
                        mm = dd == T; sh['ms'][mm, jj] = sh['up'][mm]
                ist_ = (kind == 1) | (kind == 4)
                r_ = dict(k=k, n_fp=len(fp['hit']), n_store=int(ist_.sum()), n_shadow=len(sh['s9']), n_cache=len(kind),
                          fp_hit=float(m_fp.sum()) if len(fp['hit']) else 0.0, store_fp=float(mc_fp[ist_].sum()), recent_fp=float(mc_fp[kind == 2].sum()),
                          sink_fp=float(mc_fp[kind == 0].sum()), shadow=float(m_sh.sum()) if len(sh['s9']) else 0.0, store_sh=float(mc_sh[ist_].sum()))
                if len(fp['hit']):
                    fp['hit'] += m_fp; ag = k - fp['evk']; dw = fp['evk'] - fp['exk']
                    r_['fp_age'] = [float(m_fp[(ag >= AGE_E[i]) & (ag < AGE_E[i + 1])].sum()) for i in range(len(AGE_E) - 1)]
                    r_['fp_dwell'] = [float(m_fp[(dw >= DWL_E[i]) & (dw < DWL_E[i + 1])].sum()) for i in range(len(DWL_E) - 1)]
                    r_['n_fp_dwell'] = [int(((dw >= DWL_E[i]) & (dw < DWL_E[i + 1])).sum()) for i in range(len(DWL_E) - 1)]
                    r_['fp_fresh'] = float(m_fp[fp['fresh']].sum()); r_['n_fp_fresh'] = int(fp['fresh'].sum())
                per.append(r_)
            # eviction: oldest recent chunks leave the recent region until it fits (kind 3 = dropped)
            keep = torch.ones(len(kind), dtype=torch.bool, device=DEV)
            while True:
                rec = kind == 2; rchunks = torch.unique(chk[rec])
                if int(rec.sum()) <= WN or len(rchunks) <= 1: break
                kk = int(rchunks.min()); m = rec & (chk == kk)
                kind[m] = 4; score[m] = use[m]                 # pending: whole chunk kept (frozen: later-use frozen here)
                if LOG: exk[m] = k
            while int(keep.sum()) > args.M and bool((kind == 4).any()):
                kk = int(chk[kind == 4].min()); m = (kind == 4) & (chk == kk)
                mi = m.nonzero().squeeze(1); lv = mi[isv[mi]]; uv = use[lv]; Hk = H23.pop(kk); G = group(Hk); ngroups.append(len(G)); nvt.append(len(lv))
                kind[m] = 3; keep[mi] = False
                if LOG:   # group key signatures: mean over members and KV heads, per full-attention layer
                    A = torch.zeros(len(G), len(lv), device=DEV)
                    for gi, g in enumerate(G): A[gi, g] = 1.0 / len(g)
                    Sg = torch.stack([A @ cache.layers[li].keys[0][:, lv].float().mean(0) for li in FULL], 1)   # (nG, nL, hd)
                for gi, g in enumerate(G):
                    r = lv[g[uv[g].argmax()]]; kind[r] = 1; keep[r] = True; cnt[r] = len(g)
                    score[r] = uv[g].sum()
                    if LOG: sig[r] = Sg[gi].to(torch.bfloat16); gk[r] = k
            cap_ = max(0, args.M - P - int((kind == 2).sum()) - int(((kind == 4) & keep).sum())); st_ = (kind == 1) & keep
            if int(st_.sum()) > cap_:
                si = st_.nonzero().squeeze(1)
                eff = score[si] / (k - chk[si]).clamp_min(1).float() if var == 'age' else score[si]
                keep[si[~select(si, chk[si], eff, cap_)]] = False
            if not bool(keep.all()):
                if LOG:
                    gone = ~keep
                    fi = (gone & (kind == 1)).nonzero().squeeze(1)              # trimmed representatives = evicted groups
                    if len(fi):
                        FP = torch.cat([FP, sig[fi]], 0)
                        for key_, val in (('evk', torch.full((len(fi),), k, dtype=torch.long, device=DEV)), ('exk', exk[fi]), ('cnt', cnt[fi]),
                                          ('chk', chk[fi]), ('hit', torch.zeros(len(fi), device=DEV)), ('fresh', gk[fi] == k)): fp[key_] = torch.cat([fp[key_], val])
                        if len(FP) > args.fpcap:
                            nd = len(FP) - args.fpcap
                            fp_done.append(dict(hit=fp['hit'][:nd].cpu(), evk=fp['evk'][:nd].cpu(), exk=fp['exk'][:nd].cpu(), cnt=fp['cnt'][:nd].cpu(), fresh=fp['fresh'][:nd].cpu(), outk=k))
                            FP = FP[nd:]; fp = {kk_: vv[nd:] for kk_, vv in fp.items()}
                    vi = (gone & isv).nonzero().squeeze(1)                     # evicted visual tokens: shadow candidates
                    if len(vi):
                        pick = torch.from_numpy(np.isin(np.arange(n_ev, n_ev + len(vi)), target)).to(DEV); n_ev += len(vi); vi = vi[pick]
                        if len(vi):
                            for j, li in enumerate(FULL): SK[j] = torch.cat([SK[j], cache.layers[li].keys[:, :, vi]], 2)
                            for key_, val in (('s9', use[vi]), ('chk', chk[vi]), ('exk', exk[vi]), ('evk', torch.full((len(vi),), k, dtype=torch.long, device=DEV)),
                                              ('up', upost[vi]), ('ms', msv[vi]), ('grep', kind[vi] == 1)): sh[key_] = torch.cat([sh[key_], val])
                ki = keep.nonzero().squeeze(1)
                for li in FULL:
                    Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, ki]; Lr.values = Lr.values[:, :, ki]
                kind, chk, score, cnt, use, pos, isv = kind[ki], chk[ki], score[ki], cnt[ki], use[ki], pos[:, ki], isv[ki]
                if LOG: exk, upost, msv, sig, gk = exk[ki], upost[ki], msv[ki], sig[ki], gk[ki]
            assert int(kind.eq(3).sum()) == 0 and cache.layers[FULL[0]].keys.shape[2] == len(kind)
            for kk in [c for c in H23 if not bool(((chk == c) & ((kind == 2) | (kind == 4))).any())]: H23.pop(kk)   # free grouping inputs of chunks no longer pending
            assert len(kind) <= args.M, (len(kind), args.M)
            for x in at.get(k, []):
                if (var, x['id']) in DONE: continue
                mp = maxpos(S, k); full_tok = P + sum(chunk_tok[:k + 1])
                ist = (kind == 1) | (kind == 4); nst = int(ist.sum()); nrec = int((kind == 2).sum())
                lg = ask(S, cache, mp, x); pred = int(lg.argmax())
                w(dict(kind='q', reading=var, variant=var, halflife=args.halflife, qfile=args.qfile, cond='store', score_kind='use', buckets=0, prompt=args.prompt,
                       align=args.align, M=args.M, id=x['id'], task=x['task'], track=x['track'], video=v, realtime=x['realtime'], nvis=k + 1, full_tokens=full_tok,
                       n_prefix=P, n_recent=nrec, n_store=nst, n_read=len(kind), logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'],
                       correct=int(pred == x['gt']), retention=round(len(kind) / full_tok, 4), gpu=GPU, job=JOB, seed=seed, part=args.part, nparts=args.nparts))
        st_i = ((kind == 1) | (kind == 4)).nonzero().squeeze(1); age_s = (nC - 1 - chk[st_i]).float()
        sinfo = dict(store_age_q=[round(float(t), 1) for t in torch.quantile(age_s, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], device=DEV))] if len(st_i) else None,
                     store_frac_last600=float((age_s < 600).float().mean()) if len(st_i) else None,
                     store_frac_first_half=float((chk[st_i] < nC // 2).float().mean()) if len(st_i) else None)
        if LOG:
            vs = st_i[isv[st_i]]
            torch.save(dict(video=v, nC=nC, p_shadow=p_sh, nvis_all=nvis_all, ms_t=MS_T, age_e=AGE_E, dwell_e=DWL_E,
                            shadow={kk_: vv.cpu() for kk_, vv in sh.items()},
                            store_final=dict(s9=use[vs].cpu(), chk=chk[vs].cpu(), exk=exk[vs].cpu(), up=upost[vs].cpu(), ms=msv[vs].cpu(), cnt=cnt[vs].cpu(), score=score[vs].cpu()),
                            fp_done=fp_done, fp_live=dict(hit=fp['hit'].cpu(), evk=fp['evk'].cpu(), exk=fp['exk'].cpu(), cnt=fp['cnt'].cpu(), fresh=fp['fresh'].cpu()), per=per),
                       logf(v) + '.tmp')
            os.replace(logf(v) + '.tmp', logf(v))
    t1 = time.time()
    if not all(98 <= t <= 112 for t in vis_tok): print('WARN visual tokens per chunk outside 98-112', v, min(vis_tok), max(vis_tok), flush=True)
    w(dict(kind='video', variant=var, M=args.M, video=v, chunks=nC, wh=list(wh), P=P, logged=int(LOG), vis_tok_mean=float(np.mean(vis_tok)), vis_tok_min=min(vis_tok),
           vis_tok_max=max(vis_tok), chunk_tok_mean=float(np.mean(chunk_tok)), sec_stream=round(t1 - t0, 1), sec_per_chunk=round((t1 - t0) / nC, 3),
           mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, seed=seed, keepvc=int(keepvc),
           rng_end=hashlib.md5(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()[:12],
           groups_per_chunk_mean=float(np.mean(ngroups)) if ngroups else None, visual_per_grouped_chunk=float(np.mean(nvt)) if nvt else None, **sinfo))
    del cache; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

def todo_vars(v):
    out = []
    for var in VARS:
        lg = var == 'frozen' and v in LOGV
        if not all((var, x['id']) in DONE for x in byv[v]) or (lg and not os.path.exists(logf(v))): out.append(var)
    return out
todo = [i for i, v in enumerate(vids) if todo_vars(vids[i])]
print('variants', VARS, 'M', args.M, 'videos', len(vids), 'todo', len(todo), 'logged', sum(vids[i] in LOGV for i in todo), flush=True)
ex = ThreadPoolExecutor(1); fut = {}
def prefetch(j):
    if j < len(todo) and todo[j] not in fut: fut[todo[j]] = ex.submit(build_cpu, vids[todo[j]])
prefetch(0)
for j, i in enumerate(todo):
    v = vids[i]; Bc, wh = fut.pop(i).result(); prefetch(j + 1)
    S = build_gpu(Bc); del Bc
    tv = todo_vars(v); vc_ok = int((S['ids'] == VTOK).sum()) * 4096 * 2 < 10e9   # keep vision features on the GPU for later variants only if < 10 GB
    for n_, var in enumerate(tv):
        run_video(v, S, wh, var, LOG=(var == 'frozen' and v in LOGV), keepvc=vc_ok and (n_ < len(tv) - 1))   # same features either way (recomputed if dropped)
        print(j + 1, '/', len(todo), v, var, 'chunks', len(S['spans']), flush=True)
    del S
print('ALL_DONE', flush=True)
