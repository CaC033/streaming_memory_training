"""Unified KV design, step 1: stream each LVBench video once (4K window + carried DeltaNet state, 1 fps, 16 s chunks, 320x240) and keep a
bounded store online. Two stores, both real KV of evicted visual/all tokens, ranked by later-use (attention received while in the window,
question-free, fixed at eviction): (a) most-used single tokens (per-chunk cap 5%); (b) groups of similar visual tokens within an evicted chunk
(layer-23-input hidden cosine > 0.7, greedy leader), each kept as the member with the highest later-use plus its member count (per-chunk cap 6%),
group score = summed member later-use. Each store is pruned online to the top CAPMAX entries (scores never change after eviction, so this equals
the global top-CAPMAX at the end). Saved per video: window cache, both stores (sorted by score), post text, max position, all questions."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096)
ap.add_argument('--capmax', type=int, default=8192)
args = ap.parse_args(); OD = os.path.dirname(args.out); os.makedirs(OD, exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
W = args.window; CH = 16; CAPMAX = args.capmax; KEEPF = 0.05; GCAP = 0.06
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]
byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
vids = args.videos.split(':') if args.videos else sorted(byv)
done = set(json.loads(l)['video'] for l in open(args.out) if json.loads(l).get('kind') == 'video') if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
def build_video(v):
    vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]
    chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[c]) for c in chunks], video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16); del arr
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T)), T
def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def group(X, tau=0.7):
    X = F.normalize(X.float(), dim=-1); S_ = (X @ X.T) > tau; free = torch.ones(len(X), dtype=torch.bool, device=DEV); out = []
    while free.any():
        i = int(free.nonzero()[0]); mem = free & S_[i]; mem[i] = True; out.append(mem.nonzero().squeeze(1)); free &= ~mem
    return out
class Store:
    """bounded store: per full-attention layer K, V (4, n, 256) fp16 on CPU, score (n,), count (n,), chunk id (n,)"""
    def __init__(s): s.K = [None] * len(FULL); s.V = [None] * len(FULL); s.sc = torch.zeros(0); s.n = torch.zeros(0, dtype=torch.long); s.ch = torch.zeros(0, dtype=torch.long)
    def add(s, Ks, Vs, sc, n, ch):
        for j in range(len(FULL)):
            s.K[j] = Ks[j] if s.K[j] is None else torch.cat([s.K[j], Ks[j]], 1); s.V[j] = Vs[j] if s.V[j] is None else torch.cat([s.V[j], Vs[j]], 1)
        s.sc = torch.cat([s.sc, sc]); s.n = torch.cat([s.n, n]); s.ch = torch.cat([s.ch, ch])
        if len(s.sc) > 2 * CAPMAX: s.prune()
    def prune(s):
        o = s.sc.argsort(descending=True)[:CAPMAX]
        s.K = [k[:, o] for k in s.K]; s.V = [v[:, o] for v in s.V]; s.sc = s.sc[o]; s.n = s.n[o]; s.ch = s.ch[o]
    def dump(s): s.prune(); return dict(K=s.K, V=s.V, score=s.sc, count=s.n, chunk=s.ch)
for v in vids:
    if v in done: continue
    t0 = time.time(); S, T = build_video(v); nC = len(S['spans']); P = S['P']; t1 = time.time()
    cache = fwd(S, 0, P, None); win = []; use = {}; H23 = {}; TOK = Store(); GRP = Store(); ntot = 0; ngrp = 0; gsz = []
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]
            CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
            H23[k] = H[23][S['ids'][a:b] == VTOK].clone()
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
                    o0, o1 = pos_in[kk]; nt = o1 - o0; u = use.pop(kk, torch.zeros(nt, device=DEV)); ntot += nt; a_, b_ = S['spans'][kk]
                    top = u.topk(max(1, int(KEEPF * nt))).indices
                    TOK.add([cache.layers[li].keys[0, :, o0 + top].half().cpu() for li in FULL], [cache.layers[li].values[0, :, o0 + top].half().cpu() for li in FULL],
                            u[top].float().cpu(), torch.ones(len(top), dtype=torch.long), torch.full((len(top),), kk))
                    lv = (S['ids'][a_:b_] == VTOK).nonzero().squeeze(1); uv = u[lv]
                    G = group(H23.pop(kk)); ngrp += len(G); gsz += [len(g) for g in G]
                    G = sorted(G, key=lambda g: -float(uv[g].sum()))[:max(1, int(GCAP * nt))]
                    rep = torch.tensor([int(lv[g[uv[g].argmax()]]) for g in G], device=DEV)
                    GRP.add([cache.layers[li].keys[0, :, o0 + rep].half().cpu() for li in FULL], [cache.layers[li].values[0, :, o0 + rep].half().cpu() for li in FULL],
                            torch.tensor([float(uv[g].sum()) for g in G]), torch.tensor([len(g) for g in G]), torch.full((len(G),), kk))
                apply_keep(cache, win, keep, P); win = keep
        mp = maxpos(S, nC - 1); t2 = time.time()
        cs = {i: ((L.keys.cpu(), L.values.cpu()) if i in FULL else (L.recurrent_states.cpu(), L.conv_states.cpu())) for i, L in enumerate(cache.layers)}
        torch.save(dict(video=v, post=S['post'], mp=mp, cache=cs, tok=TOK.dump(), grp=GRP.dump(), questions=byv[v], chunks=nC, n_evicted=ntot), f'{OD}/{v}.pt')
        fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, frames=T, n_evicted=ntot, n_groups=ngrp, mean_group=float(np.mean(gsz)) if gsz else 0,
                                 mean_count_top4096=float(GRP.n[:4096].float().mean()), sec_build=round(t1 - t0, 1), sec_stream=round(t2 - t1, 1),
                                 mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'chunks', nC, 'build %.0fs stream %.0fs mem %.1fGB' % (t1 - t0, t2 - t1, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    del cache, S, TOK, GRP; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
