"""Experiment A. LVBench streamed (1 fps, 16 s chunks, 4K window, native state); extra store fixed at B tokens total.
Store policies: fixed chunks + later-use / random eviction; segments by layer-8 index (merge if cosine >= tau), within-segment dedup, global or
segment-balanced eviction; store 5% per chunk and read either all or only the segments the question's index ranks first (read budget B);
question-aware upper bound (B tokens picked by question attention over all evicted tokens). All questions asked at video end."""
import os, sys, json, time, math, copy, argparse, glob
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096)
ap.add_argument('--budget', type=int, default=4096); ap.add_argument('--taus', default='0.6,0.7,0.8'); ap.add_argument('--dedup', type=float, default=0.9)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
W = args.window; B = args.budget; CH = 16
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
vids = args.videos.split(':')
done = set(json.loads(l)['video'] for l in open(args.out) if json.loads(l).get('kind') == 'video') if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
# ---- layer-8 index hook
HK = {'on': False, 'h': None}
def _post7(mod, a, kw, out):
    if HK['on']: HK['h'] = lm.layers[8].input_layernorm((out[0] if isinstance(out, (tuple, list)) else out)[0]).detach()
lm.layers[7].register_forward_hook(_post7, with_kwargs=True)
# ---- centring vectors and tau from the NExT-QA caches (no LVBench data involved)
t0 = time.time(); TR = torch.load('results/lab/splice_train_p0.pt', weights_only=False)
mu8 = torch.stack([x.float().mean(0) for r in TR for x in r['F8']]).mean(0).to(DEV)
TAUS = [float(x) for x in args.taus.split(',')]
del TR
QB = torch.load('results/lab/qbank.pt', weights_only=False); muq = torch.stack([v.float().mean(0) for v in QB.values()]).mean(0).to(DEV); del QB
print('centring ready %.0fs' % (time.time() - t0), flush=True)
def qlabel(q):
    ids = torch.tensor(proc.tokenizer.encode(q, add_special_tokens=False), device=DEV)[None]
    with torch.no_grad(): HK['on'] = True; lm(input_ids=ids, use_cache=False); HK['on'] = False
    return F.normalize(HK['h'].float().mean(0) - muq, dim=0)
def build_video(v):
    vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]; chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False); pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[c]) for c in chunks], video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16); del arr
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T)), T, [(c[0], c[-1] + 1) for c in chunks]
def snapshot(cache):
    return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
def ask(S, cache, mem, mp, q):
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    lg = answer(S, cache, mp, q)[0][:4].log_softmax(0).cpu().numpy().round(4).tolist()
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
    restore(cache, st); return lg
def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def att_sum(qv, K):
    """sum over heads and queries of softmax attention per key, one kv-head group at a time (memory-safe for ~200K keys)"""
    rep = qv.shape[1] // K.shape[1]; out = torch.zeros(K.shape[2], device=K.device)
    for h in range(qv.shape[1]):
        lg = (qv[0, h].float() @ K[0, h // rep].float().T) / math.sqrt(qv.shape[-1]); out += torch.softmax(lg, -1).sum(0); del lg
    return out
# ---- store with a fixed total budget
class Store:
    """items: dict chunk -> (idx LongTensor on cpu of kept token offsets within chunk, score FloatTensor). seg: chunk -> segment id."""
    def __init__(s, budget, policy, dedup=False, balanced=False):
        s.B, s.policy, s.dedup, s.balanced = budget, policy, dedup, balanced; s.items = {}; s.n = 0; s.H = {}  # H: chunk -> (n_kept, 4096) half on GPU for dedup
    def add(s, kk, score, segid, Hc, segs_of, g):
        n = len(score); keep = torch.ones(n, dtype=torch.bool, device=DEV)
        if s.dedup and Hc is not None:
            ref = [s.H[c] for c in s.items if (segs_of[c] == segid if s.policy == 'segment' else True) and c in s.H]
            if ref:
                R = F.normalize(torch.cat(ref).float(), dim=-1); Z = F.normalize(Hc.float(), dim=-1)
                for i0 in range(0, n, 256):
                    mx = (Z[i0:i0 + 256] @ R.T).max(1).values; keep[i0:i0 + 256] &= mx < args.dedup
        idx = keep.nonzero().squeeze(1)
        if len(idx) == 0: return
        sc = score[idx] if s.policy != 'random' else torch.rand(len(idx), device=DEV, generator=g)
        s.items[kk] = (idx, sc); s.n += len(idx)
        if s.dedup and Hc is not None: s.H[kk] = Hc[idx].half()
        s.evict(segs_of)
    def evict(s, segs_of):
        if s.n <= s.B: return
        if not s.balanced:
            allsc = torch.cat([v[1] for v in s.items.values()]); thr = allsc.topk(s.B).values.min()
            # drop tokens below threshold (ties: drop extra lowest afterwards)
            for kk in list(s.items):
                idx, sc = s.items[kk]; m = sc >= thr
                s.n -= int((~m).sum()); s.items[kk] = (idx[m], sc[m])
                if kk in s.H: s.H[kk] = s.H[kk][m]
            while s.n > s.B:
                kk = min((kk for kk in s.items if len(s.items[kk][1])), key=lambda kk: float(s.items[kk][1].min())); s.drop_min(kk)
        else:   # water-filling: each segment keeps min(count, cap) tokens, cap chosen so the total is B; within a segment keep the highest scores
            keys = list(s.items); seg = torch.tensor([segs_of[kk] for kk in keys for _ in range(len(s.items[kk][1]))], device=DEV)
            sc = torch.cat([s.items[kk][1] for kk in keys]); own = torch.cat([torch.full((len(s.items[kk][1]),), i, device=DEV) for i, kk in enumerate(keys)])
            us, inv = seg.unique(return_inverse=True); cnt = torch.bincount(inv); cs = cnt.sort().values.tolist()
            capi = None; rem = s.B
            for i, cv in enumerate(cs):
                left = len(cs) - i
                if cv * left >= rem: capi = rem // left; extra = rem - capi * left; break
                rem -= cv
            if capi is not None:
                keep = torch.zeros(len(sc), dtype=torch.bool, device=DEV)
                for j in torch.argsort(cnt, descending=True).tolist():
                    m = (inv == j).nonzero().squeeze(1)
                    if len(m) <= capi: keep[m] = True; continue
                    c_ = capi + (1 if extra > 0 else 0); extra -= 1 if extra > 0 else 0
                    keep[m[sc[m].topk(c_).indices]] = True
                for i, kk in enumerate(keys):
                    mk = keep[own == i]; idx, scc = s.items[kk]; s.items[kk] = (idx[mk], scc[mk])
                    if kk in s.H: s.H[kk] = s.H[kk][mk]
                s.n = int(keep.sum())
        for kk in [kk for kk in s.items if len(s.items[kk][0]) == 0]: s.items.pop(kk); s.H.pop(kk, None)
    def drop_min(s, kk):
        idx, sc = s.items[kk]; j = int(sc.argmin()); m = torch.ones(len(sc), dtype=torch.bool, device=DEV); m[j] = False
        s.items[kk] = (idx[m], sc[m]); s.n -= 1
        if kk in s.H: s.H[kk] = s.H[kk][m]
    def kv(s, cpu_kv, chunks=None):
        parts = []
        for kk in sorted(s.items):
            if chunks is not None and kk not in chunks: continue
            idx = s.items[kk][0].cpu()
            if len(idx) == 0: continue
            parts.append([(K[:, :, idx].to(DEV), V[:, :, idx].to(DEV)) for K, V in cpu_kv[kk]])
        return None if not parts else [(torch.cat([p[i][0] for p in parts], 2), torch.cat([p[i][1] for p in parts], 2)) for i in range(len(FULL))]
    def count(s, chunks): return sum(len(s.items[kk][0]) for kk in s.items if kk in chunks)
for v in vids:
    if v in done: continue
    t0 = time.time(); S, T, ctimes = build_video(v); nC = len(S['spans']); P = S['P']; t1 = time.time()
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0); win = []; use = {}; g = torch.Generator(device=DEV).manual_seed(0)
    cpu_kv = {}; H8 = {}; SEGS = {t: [] for t in TAUS}; SEGOF = {t: {} for t in TAUS}
    stores = {'fixed chunks, later-use': (Store(B, 'global'), None), 'fixed chunks, random': (Store(B, 'random'), None),
              'no segments, dedup, later-use': (Store(B, 'global', dedup=True), None)}
    for t in TAUS:
        stores[f'segments {t}, dedup, balanced'] = (Store(B, 'segment', dedup=True, balanced=True), t)
        stores[f'segments {t}, no dedup, balanced'] = (Store(B, 'segment', balanced=True), t)
        stores[f'segments {t}, dedup, global later-use'] = (Store(B, 'segment', dedup=True), t)
    store5 = {}   # chunk -> idx of top 5% later-use tokens
    ZERO = {c_: 0 for c_ in range(nC)}
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; cA = fwd(S, a, b, cA, [k])
            CAP['on'] = True; CAP['H'] = {}; HK['on'] = True; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; HK['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
            m = S['ids'][a:b] == VTOK; h8 = HK['h'][m]; H8[k] = h8.half()
            lab = F.normalize(h8.float().mean(0) - mu8, dim=0)
            for t in TAUS:     # online segmentation by index: compare with all existing segments
                segs, seg_of = SEGS[t], SEGOF[t]
                if segs:
                    sims = torch.stack([F.normalize(s_[0], dim=0) @ lab for s_ in segs]); j = int(sims.argmax())
                    if float(sims[j]) >= t: segs[j][0].add_(lab); segs[j][1].append(k); seg_of[k] = j; continue
                segs.append([lab.clone(), [k]]); seg_of[k] = len(segs) - 1
            win.append((k, b - a)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + att(queries(H, li, S['pos'][:, :, a:b], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                for kk, nn_ in win:
                    if kk in {x for x, _ in keep}: continue
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); nvis = o1 - o0
                    cpu_kv[kk] = [(cache.layers[li].keys[:, :, o0:o1].cpu(), cache.layers[li].values[:, :, o0:o1].cpu()) for li in FULL]
                    mvis = (S['ids'][S['spans'][kk][0]:S['spans'][kk][1]] == VTOK); Hc = torch.zeros(nvis, 4096, dtype=torch.half, device=DEV); Hc[mvis] = H8.pop(kk)
                    for st, t in stores.values(): so = SEGOF[t] if t is not None else ZERO; st.add(kk, u, so[kk], Hc, so, g)
                    store5[kk] = u.topk(max(1, round(0.05 * nvis))).indices.sort().values.cpu()
                apply_keep(cache, win, keep, P); win = keep
        # ---- question time
        mp = maxpos(S, nC - 1); t2 = time.time(); ev_chunks_all = set(cpu_kv)
        mems = {name: st.kv(cpu_kv) for name, (st, t) in stores.items()}
        kv5_all = Store.kv(type('o', (), {'items': {kk: (store5[kk], None) for kk in store5}})(), cpu_kv) if store5 else None
        n5 = 0 if kv5_all is None else int(kv5_all[0][0].shape[2])
        # positions of evicted chunks inside cA (full cache), for the question-aware upper bound
        offA = {}; o = P
        for kk in range(nC): offA[kk] = (o, o + S['spans'][kk][1] - S['spans'][kk][0]); o += S['spans'][kk][1] - S['spans'][kk][0]
        for x in byv[v]:
            r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={}, diag={})
            q = x['question']; ev = [kk for kk, (s0, s1) in enumerate(ctimes) if s0 < x['b'] + 1 and s1 > x['a']]; ev_ev = [e for e in ev if e in cpu_kv]
            r['ev_chunks'] = ev; r['ev_evicted'] = len(ev_ev)
            r['res']['window only'] = ask(S, cache, None, mp, q); r['res']['full KV'] = ask(S, cA, None, mp, q)
            for name, mem in mems.items():
                r['res'][name] = ask(S, cache, mem, mp, q); r['diag'][name] = dict(n=0 if mem is None else int(mem[0][0].shape[2]), ev_tokens=stores[name][0].count(set(ev_ev)))
            ql = qlabel(q)
            if kv5_all is not None:
                r['res']['store 5%, read all'] = ask(S, cache, kv5_all, mp, q); r['diag']['store 5%, read all'] = dict(n=n5)
            for t in TAUS:
                segs, seg_of = SEGS[t], SEGOF[t]; seg_labels = torch.stack([F.normalize(s_[0], dim=0) for s_ in segs]); seg_chunks = [set(s_[1]) for s_ in segs]
                order = (seg_labels @ ql).argsort(descending=True).tolist(); ev_segs = {seg_of[e] for e in ev_ev}
                r['diag'][f'segments {t}'] = dict(n_segments=len(segs), ev_segments=len(ev_segs), ev_in_top3=len(set(order[:3]) & ev_segs) / max(1, len(ev_segs)),
                                                   ev_chunk_recall_top3=len({c for j in order[:3] for c in seg_chunks[j]} & set(ev_ev)) / max(1, len(ev_ev)))
                if kv5_all is None: continue
                chosen = set(); tot = 0
                for j in order:
                    cs = [c for c in seg_chunks[j] if c in store5]; nn_ = sum(len(store5[c]) for c in cs)
                    if tot + nn_ > B and chosen: continue
                    chosen |= set(cs); tot += nn_
                    if tot >= 0.9 * B: break
                kvr = Store.kv(type('o', (), {'items': {kk: (store5[kk], None) for kk in chosen}})(), cpu_kv)
                r['res'][f'store 5%, read segments {t} by index'] = ask(S, cache, kvr, mp, q)
                r['diag'][f'store 5%, read segments {t} by index'] = dict(n=0 if kvr is None else int(kvr[0][0].shape[2]), ev_tokens=sum(len(store5[c]) for c in chosen if c in ev_ev))
                ocs = {c for j in ev_segs for c in seg_chunks[j] if c in store5}
                kvo = Store.kv(type('o', (), {'items': {kk: (store5[kk], None) for kk in ocs}})(), cpu_kv) if ocs else None
                r['res'][f'store 5%, read true evidence segments {t}'] = ask(S, cache, kvo, mp, q); r['diag'][f'store 5%, read true evidence segments {t}'] = dict(n=0 if kvo is None else int(kvo[0][0].shape[2]))
            # question-aware upper bound: B tokens by question attention over all evicted tokens (keys from the full cache)
            cq = copy.deepcopy(cache); CAP['on'] = True; CAP['H'] = {}; answer(S, cq, mp, q); CAP['on'] = False; HQ = CAP['H']; del cq
            sc = {kk: torch.zeros(offA[kk][1] - offA[kk][0], device=DEV) for kk in cpu_kv}
            for li in FULL:
                nq = HQ[li].shape[0]; qv = queries(HQ, li, (mp + 1 + torch.arange(nq, device=DEV)).view(1, 1, -1).expand(3, 1, -1), n=nq)
                A = att_sum(qv, cA.layers[li].keys)
                for kk in cpu_kv: sc[kk] += A[offA[kk][0]:offA[kk][1]]
            allsc = torch.cat([sc[kk] for kk in sorted(cpu_kv)]); thr = allsc.topk(min(B, len(allsc))).values.min()
            ub = type('o', (), {'items': {kk: ((sc[kk] >= thr).nonzero().squeeze(1), None) for kk in cpu_kv}})()
            kvu = Store.kv(ub, cpu_kv); r['res']['question-aware upper bound'] = ask(S, cache, kvu, mp, q); r['diag']['question-aware upper bound'] = dict(n=0 if kvu is None else int(kvu[0][0].shape[2]))
            fo.write(json.dumps(dict(r, kind='q')) + '\n')
        fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, frames=T, n_segments={str(t): len(SEGS[t]) for t in TAUS}, seg_sizes={str(t): [len(s_[1]) for s_ in SEGS[t]] for t in TAUS}, sec_build=round(t1 - t0, 1), sec_stream=round(t2 - t1, 1), sec_q=round(time.time() - t2, 1), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'chunks', nC, 'segments', {t: len(SEGS[t]) for t in TAUS}, 'build %.0fs stream %.0fs q %.0fs mem %.1fGB' % (t1 - t0, t2 - t1, time.time() - t2, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    del cache, cA, stores, mems, cpu_kv, S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
