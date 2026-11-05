"""ovo-25 (ideation run 10, card 4 step 1; zero training, one stream variant): premise test for "self-description attention as a retention
signal for store A". Copied from ovo_stream11.py (md5 c3876b8f76660dbd7035372866d8c088); the store path is variant A of ovo_stream11 unchanged
(= ovo_stream6 store main: frozen later-use, lazy grouping at layer-23 cosine > 0.7, global top-score trim, M = 8192, recent 1,024).
No hold region, no rank transform, nothing about the store is changed by the descriptions.
Descriptions: the event notes that ovo-18 wrote while streaming (results/lvb_s18/rec/<video>.json 'events' = [a, b, text]; chunks a..b-1;
written from transient high-res frame pairs in a fresh context). Each description is attributed at the chunk where ovo-18 wrote it:
chunk b for events ended by a visual boundary (length < 60 and b < number of chunks), chunk b-1 for events cut at 60 s or flushed at the end.
Attribution: '\\n' + text forwarded on a fork of the live cache (sink + store + pending + recent, nothing masked); KV and DeltaNet states
restored and the CUDA RNG forked, as in ovo_stream11.attribute (its Xnull smoke gate showed bitwise restore). Per key: attention mass of the
description tokens (after the newline) summed over heads and the 8 full-attention layers, averaged over description tokens (attr), and the
value-norm weighted version (attrv).
Logged per video (<outdir>/v/<video>.npz): for every attributed event, the visual tokens of chunks a..b-1 still present in the cache
(token id, chunk, kind, current score, count, attr, attrv) plus the event's attention shares; the frozen later-use of every visual token at the
moment it leaves the recent window (token id, value); grouping maps (member token id -> representative token id); the visual token ids present
at each question chunk. Per question (<outdir>/v/<video>.jsonl): answer logits and evidence-span kept tokens exactly as ovo_stream11 variant A.
"""
import os, sys, json, time, math, argparse, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--evdir', default='results/lvb_s18/rec', help='ovo-18 record folder (events) under ovo_bench')
ap.add_argument('--attr', type=int, default=1, help='0: stream only (smoke comparison)')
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
OD = os.path.abspath(args.outdir); VD = f'{OD}/v'; os.makedirs(VD, exist_ok=True)
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc3 import *          # model, proc, lm, LT, fwd, build_gpu, answer, maxpos, CAP, FULL, VTOK, LET, LETTERS, DEV, queries, apply_rotary_pos_emb
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
torch.manual_seed(args.seed)
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
MS = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results'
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
def load_events(v, nC):
    """ovo-18 events of video v -> list of (attribution chunk, a, b, text, why) in time order; only events whose attribution chunk < nC.
    ovo_stream18 writes at most one note per chunk: boundary at chunk k ends the event at k-1 (written at chunk b); 60-s events and flushes
    at a question chunk end at the current chunk (written at chunk b-1). The classification must reproduce ovo-18's trigger counts."""
    R = json.load(open(f'{B}/{args.evdir}/{v}.json')); assert R['video'] == v and R['zthr'] == 1.5 and R['maxev'] == 60 and R['minev'] == 8
    qch = {nvis(x['realtime']) - 1 for x in byv[v]}
    out = []; prev = 0; cnt_ = {'boundary': 0, 'max': 0, 'flush': 0}
    for a_, b_, t_ in R['events']:
        a_, b_ = int(a_), int(b_); assert a_ == prev and b_ > a_, (v, a_, b_, prev); prev = b_
        L = b_ - a_; why = 'max' if L >= 60 else ('flush' if (b_ - 1) in qch else 'boundary'); cnt_[why] += 1
        kw = b_ - 1 if why != 'boundary' else b_
        if kw < nC: out.append((kw, a_, b_, t_, why))
    assert cnt_ == {k_: R['triggers'].get(k_, 0) for k_ in cnt_}, ('trigger counts differ from ovo-18', v, cnt_, R['triggers'])
    assert len({e[0] for e in out}) == len(out), 'two events attributed at the same chunk'
    return out, R['n_events']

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

def run_video(v, S, wh, keepvc, events, rows, npz):
    seed = args.seed * 100003 + ALLV.index(v); torch.manual_seed(seed)   # same query draws as ovo_stream11 variant A for the same video list
    qs = sorted(byv[v], key=lambda x: x['realtime']); at = {}
    for x in qs: at.setdefault(nvis(x['realtime']) - 1, []).append(x)
    nC = len(S['spans']); P = S['P']; ids = S['ids']
    vis_tok = [int((ids[a:b] == VTOK).sum()) for a, b in S['spans']]; chunk_tok = [b - a for a, b in S['spans']]
    WN = args.recent; evat = {e[0]: e for e in events}
    t0 = time.time(); t_attr = 0.0; n_attr = 0
    fz_t, fz_u, gm_t, gr_t = [], [], [], []                         # frozen later-use log; grouping map member -> representative
    E_rows = {k_: [] for k_ in ('ev', 'tid', 'chk', 'kind', 'score', 'cnt', 'use', 'attr', 'attrv')}; Q_t = {}
    with torch.no_grad():
        cache = fwd(S, 0, P, None)
        kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
        score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
        pos = S['pos'][:, 0, :P].clone(); isv = torch.zeros(P, dtype=torch.bool, device=DEV); H23 = {}; ngroups = []; nvt = []
        tid = torch.arange(P, dtype=torch.long, device=DEV); ntid = P
        for k in range(nC):
            a, b = S['spans'][k]
            CAP['on'] = True; CAP['H'] = {}
            cache = fwd(S, a, b, cache, [k]); CAP['on'] = False
            if not keepvc: S['VC'].pop(k, None)
            L = b - a
            kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
            score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
            use = torch.cat([use, torch.zeros(L, device=DEV)]); pos = torch.cat([pos, S['pos'][:, 0, a:b]], 1); isv = torch.cat([isv, ids[a:b] == VTOK])
            tid = torch.cat([tid, torch.arange(ntid, ntid + L, dtype=torch.long, device=DEV)]); ntid += L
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
                mv_ = m & isv; fz_t.append(tid[mv_].cpu()); fz_u.append(use[mv_].cpu())
            grp_ok = (kind == 4)
            while int(keep.sum()) > args.M and bool(grp_ok.any()):
                kk = int(chk[grp_ok].min()); m = (kind == 4) & (chk == kk)
                mi = m.nonzero().squeeze(1); lv = mi[isv[mi]]; uv = use[lv]; Hk = H23.pop(kk); G = group(Hk); ngroups.append(len(G)); nvt.append(len(lv))
                kind[m] = 3; keep[mi] = False; grp_ok = grp_ok & ~m
                for g in G:
                    r = lv[g[uv[g].argmax()]]; kind[r] = 1; keep[r] = True; cnt[r] = len(g)
                    score[r] = uv[g].sum()
                    gm_t.append(tid[lv[g]].cpu()); gr_t.append(tid[r].repeat(len(g)).cpu())
            cap_ = max(0, args.M - P - int((kind == 2).sum()) - int(((kind == 4) & keep).sum())); st_ = (kind == 1) & keep
            if int(st_.sum()) > cap_:
                si = st_.nonzero().squeeze(1)
                keep[si[~select(si, chk[si], score[si], cap_)]] = False
            if not bool(keep.all()):
                ki = keep.nonzero().squeeze(1)
                for li in FULL:
                    Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, ki]; Lr.values = Lr.values[:, :, ki]
                kind, chk, score, cnt, use, pos, isv, tid = kind[ki], chk[ki], score[ki], cnt[ki], use[ki], pos[:, ki], isv[ki], tid[ki]
            assert int(kind.eq(3).sum()) == 0 and cache.layers[FULL[0]].keys.shape[2] == len(kind)
            for kk in [c for c in H23 if not bool(((chk == c) & ((kind == 2) | (kind == 4))).any())]: H23.pop(kk)
            assert len(kind) <= args.M, (len(kind), args.M)
            if args.attr and k in evat:   # description attention on the live cache at the chunk where ovo-18 wrote this event
                _, ea_, eb_, txt_, why_ = evat[k]; ei = events.index(evat[k])
                torch.cuda.synchronize(); ta = time.time()
                sub = torch.arange(len(kind), device=DEV)
                mm, mmv, selfm, nqt = attribute(S, cache, k, sub, txt_)
                torch.cuda.synchronize(); t_attr += time.time() - ta; n_attr += 1
                evm = isv & (chk >= ea_) & (chk < eb_); ii = evm.nonzero().squeeze(1)
                for k_, t_ in (('tid', tid), ('chk', chk), ('kind', kind), ('score', score), ('cnt', cnt), ('use', use)): E_rows[k_].append(t_[ii].cpu())
                E_rows['attr'].append(mm[ii].cpu()); E_rows['attrv'].append(mmv[ii].cpu()); E_rows['ev'].append(torch.full((len(ii),), ei, dtype=torch.long))
                tm = float(mm.sum()) + selfm; stm = ((kind == 1) | (kind == 4)) & ~evm; rcm = (kind == 2) & ~evm
                rows.append(dict(kind='event', video=v, ev=ei, k=k, a=ea_, b=eb_, why=why_, nq=nqt, n_present=len(ii), n_total=int(sum(vis_tok[c] for c in range(ea_, eb_))),
                                 share_event=float(mm[ii].sum()) / tm, share_store=float(mm[stm].sum()) / tm, share_recent=float(mm[rcm].sum()) / tm,
                                 share_sink=float(mm[kind == 0].sum()) / tm, share_self=selfm / tm,
                                 store_q25=float(score[kind == 1].quantile(0.25)) if bool((kind == 1).any()) else None))
            for x in at.get(k, []):
                mp = maxpos(S, k); full_tok = P + sum(chunk_tok[:k + 1])
                ist = (kind == 1) | (kind == 4); nst = int(ist.sum()); nrec = int((kind == 2).sum())
                lg = ask(S, cache, mp, x); pred = int(lg.argmax())
                ea, eb = float(x['ev_a']), float(x['ev_b']); evm = isv & (chk >= 0) & (chk.float() < eb) & ((chk + 1).float() > ea)
                ks = [kk for kk in range(k + 1) if kk < eb and kk + 1 > ea]
                rows.append(dict(kind='q', reading='A', variant='A', qfile=args.qfile, prompt=args.prompt, align=args.align, M=args.M, id=x['id'], task=x['task'],
                                 video=v, realtime=x['realtime'], ev_a=x['ev_a'], ev_b=x['ev_b'], nvis=k + 1, full_tokens=full_tok, n_prefix=P, n_recent=nrec, n_store=nst,
                                 n_read=len(kind), ev_kept=int(evm.sum()), ev_kept_store=int((evm & ist).sum()), ev_kept_exp=int(cnt[evm].sum()),
                                 ev_total=int(sum(vis_tok[kk] for kk in ks)), logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'],
                                 correct=int(pred == x['gt']), gpu=GPU, job=JOB, seed=seed))
            if k in at: Q_t[k] = (tid[isv].cpu(), kind[isv].cpu(), cnt[isv].cpu())
    t1 = time.time()
    if not all(98 <= t <= 112 for t in vis_tok): print('WARN visual tokens per chunk outside 98-112', v, min(vis_tok), max(vis_tok), flush=True)
    cat = lambda L_, dt: torch.cat(L_).numpy() if L_ else np.zeros(0, dtype=dt)
    for k_ in E_rows: npz['e_' + k_] = cat(E_rows[k_], np.float32)
    npz['fz_tid'] = cat(fz_t, np.int64); npz['fz_use'] = cat(fz_u, np.float32); npz['g_mem'] = cat(gm_t, np.int64); npz['g_rep'] = cat(gr_t, np.int64)
    for k_, (t_, kd_, c_) in Q_t.items(): npz[f'q{k_}_tid'] = t_.numpy(); npz[f'q{k_}_kind'] = kd_.numpy(); npz[f'q{k_}_cnt'] = c_.numpy()
    rows.append(dict(kind='video', variant='A', M=args.M, video=v, chunks=nC, wh=list(wh), P=P, vis_tok_mean=float(np.mean(vis_tok)), chunk_tok_mean=float(np.mean(chunk_tok)),
                     sec_stream=round(t1 - t0, 1), sec_per_chunk=round((t1 - t0) / nC, 4), sec_attr=round(t_attr, 2), n_attr=n_attr, n_events=len(events),
                     sec_attr_per_video_s=round(t_attr / nC, 5), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, seed=seed, keepvc=int(keepvc),
                     attr=args.attr, rng_end=hashlib.md5(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()[:12],
                     groups_per_chunk_mean=float(np.mean(ngroups)) if ngroups else None))
    del cache; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

def vfile(v): return f'{VD}/{v}.jsonl'
todo = [v for v in vids if not os.path.exists(vfile(v))]
print('ovo_stream25 attr', args.attr, 'M', args.M, 'videos', len(vids), 'todo', len(todo), 'gpu', GPU, flush=True)
ex = ThreadPoolExecutor(1); fut = {}
def prefetch(j):
    if j < len(todo) and todo[j] not in fut: fut[todo[j]] = ex.submit(build_cpu, todo[j])
prefetch(0)
for j, v in enumerate(todo):
    Bc, wh = fut.pop(v).result(); prefetch(j + 1)
    S = build_gpu(Bc); del Bc
    events, n_ev_all = load_events(v, len(S['spans']))
    rows = []; npz = {}
    run_video(v, S, wh, keepvc=False, events=events, rows=rows, npz=npz)
    print(j + 1, '/', len(todo), v, 'chunks', len(S['spans']), 'events', len(events), '/', n_ev_all, flush=True)
    rows.append(dict(kind='vdone', video=v, gpu=GPU, job=JOB))
    np.savez_compressed(f'{VD}/{v}.tmp.npz', **npz); os.replace(f'{VD}/{v}.tmp.npz', f'{VD}/{v}.npz')
    with open(vfile(v) + '.tmp', 'w') as fh: fh.write(''.join(json.dumps(r) + '\n' for r in rows))
    os.replace(vfile(v) + '.tmp', vfile(v))
    del S
print('ALL_DONE', flush=True)
