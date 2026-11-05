"""Self-captions written into the model's own fast weights (the 24 Gated DeltaNet layers), no backprop.
Hypothesis: semantic content written into the native DeltaNet state by inserting each chunk's self-caption into the stream is used at answer time,
and the gain is video-specific. Four streams advance together over the same chunks (shared vision features), 4K window, 16 s chunks, 1 fps, 320x240:
  1 visual only (baseline)
  2 own captions, state only: after chunk k, the text '\nFrom mm:ss to mm:ss: <caption k>\n' is forwarded; its KV is then deleted from the
    full-attention layers, so only the DeltaNet recurrent/conv state keeps it; no position shift (DeltaNet has no positions)
  3 other-video captions, state only (same timestamps, caption text of the next video in sorted order, cyclic): content control and damage check
  4 own captions kept: caption KV stays in the window with its chunk and is evicted with it; later positions are shifted by the caption length
Each stream keeps its own bounded store (grouped real representatives + count of visual tokens, as uni_cache.py: cosine > 0.7 on layer-23 input,
per-chunk cap 6%, later-use ranking, online prune to the top 8192); questions read the top 4096 groups (count as copies) or no store.
Pre-registered: no damage: (3) - (1) >= -0.01; content: (2) - (3) >= +0.02; net: (2) - (1) >= +0.02 (all with store 4096, 1114 q, video bootstrap).
Representation checks recorded per video: cosine of layer-23 visual hidden states of the chunk after each insertion vs the baseline stream,
and cosine of the final DeltaNet recurrent states vs the baseline, per layer."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096)
ap.add_argument('--capmax', type=int, default=8192); ap.add_argument('--read', type=int, default=4096)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
W = args.window; CH = 16; CAPMAX = args.capmax; GCAP = 0.06
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]
byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
ALLV = sorted(byv)
NCAP = {v: len(json.load(open(f'results/lvb_cap/{v}.json'))['captions']) for v in ALLV}
def other_of(v):
    i = ALLV.index(v)
    for j in range(1, len(ALLV)):
        u = ALLV[(i + j) % len(ALLV)]
        if NCAP[u] >= NCAP[v]: return u
    return ALLV[(i + 1) % len(ALLV)]
OTHER = {v: other_of(v) for v in ALLV}
vids = args.videos.split(':') if args.videos else ALLV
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
    def __init__(s): s.K = [None] * len(FULL); s.V = [None] * len(FULL); s.sc = torch.zeros(0); s.n = torch.zeros(0, dtype=torch.long)
    def add(s, Ks, Vs, sc, n):
        for j in range(len(FULL)):
            s.K[j] = Ks[j] if s.K[j] is None else torch.cat([s.K[j], Ks[j]], 1); s.V[j] = Vs[j] if s.V[j] is None else torch.cat([s.V[j], Vs[j]], 1)
        s.sc = torch.cat([s.sc, sc]); s.n = torch.cat([s.n, n])
        if len(s.sc) > 2 * CAPMAX: s.prune()
    def prune(s):
        o = s.sc.argsort(descending=True)[:CAPMAX]; s.K = [k[:, o] for k in s.K]; s.V = [v[:, o] for v in s.V]; s.sc = s.sc[o]; s.n = s.n[o]
    def mem(s, C):
        s.prune(); C = min(C, len(s.sc)); n = s.n[:C].clamp(min=1).to(DEV)
        return [(s.K[j][:, :C].to(DEV).repeat_interleave(n, 1)[None].to(torch.bfloat16), s.V[j][:, :C].to(DEV).repeat_interleave(n, 1)[None].to(torch.bfloat16)) for j in range(len(FULL))]
def snapshot(cache): return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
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
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
STREAMS = ['visual only', 'own captions, state only', 'other-video captions, state only', 'own captions kept in window']
for v in vids:
    if v in done: continue
    t0 = time.time(); S, T = build_video(v); nC = len(S['spans']); P = S['P']; t1 = time.time()
    C = json.load(open(f'results/lvb_cap/{v}.json')); Co = json.load(open(f'results/lvb_cap/{OTHER[v]}.json')); assert len(C['captions']) == nC, (len(C['captions']), nC)
    def cap_ids(k, own):
        a_, b_ = C['chunk_times'][k]; pre = proc.tokenizer.encode(f'\nFrom {mmss(a_)} to {mmss(b_)}: ', add_special_tokens=False); nl = proc.tokenizer.encode('\n', add_special_tokens=False)
        mine = proc.tokenizer.encode(C['captions'][k].strip(), add_special_tokens=False)
        body = mine if own else proc.tokenizer.encode(Co['captions'][k % len(Co['captions'])].strip(), add_special_tokens=False)[:len(mine)]   # other-video text, cut to the own length
        return torch.tensor(pre + body + nl, device=DEV)
    c0 = fwd(S, 0, P, None)
    st = {s: dict(cache=copy.deepcopy(c0), win=[], use={}, H23={}, G=Store(), sh=0, ncap=0) for s in STREAMS}; del c0
    cos_vis = {s: [] for s in STREAMS[1:]}; captok = {s: [] for s in STREAMS[1:]}
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; ids = S['ids'][a:b]; e = model.get_input_embeddings()(ids[None]); m = ids == VTOK
            if m.any(): e[0, m] = vis(S, k)
            S['VC'].pop(k, None); Hbase = None; rng_k = torch.cuda.get_rng_state()
            for s in STREAMS:
                X = st[s]; cache = X['cache']
                CAP['on'] = True; CAP['H'] = {}
                cache = lm(inputs_embeds=e.clone(), position_ids=S['pos'][:, :, a:b] + X['sh'], past_key_values=cache, use_cache=True).past_key_values
                CAP['on'] = False; H = CAP['H']; h23 = H[23][m].clone()
                if s == STREAMS[0]: Hbase = h23
                elif k > 0: cos_vis[s].append(float(F.cosine_similarity(h23.float(), Hbase.float(), dim=-1).mean()))
                X['H23'][k] = h23; ncap = 0
                pos_now = S['pos'][:, :, a:b] + X['sh']
                if s != STREAMS[0]:
                    cid = cap_ids(k, s != STREAMS[2]); ncap = len(cid); mp_ = int(pos_now.max()); captok[s].append(ncap); assert ncap > 0
                    p = (mp_ + 1 + torch.arange(ncap, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
                    cache = lm(inputs_embeds=model.get_input_embeddings()(cid[None]), position_ids=p, past_key_values=cache, use_cache=True).past_key_values
                    if s == STREAMS[3]: X['sh'] += ncap
                    else:
                        for li in FULL:
                            L = cache.layers[li]; L.keys = L.keys[:, :, :-ncap]; L.values = L.values[:, :, :-ncap]
                        ncap = 0
                torch.cuda.set_rng_state(rng_k)   # identical later-use query draws in every stream
                X['ncap'] += ncap; win = X['win']; win.append((k, b - a + ncap)); off = P; pos_in = {}
                for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
                for kk in pos_in:
                    if kk == k: continue
                    o0, o1 = pos_in[kk]; tot = 0
                    for li in FULL: tot = tot + att(queries(H, li, pos_now, n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                    X['use'][kk] = X['use'].get(kk, 0) + tot
                keep = keep_recent(win, W)
                if len(keep) < len(win):
                    for kk, nn_ in win:
                        if kk in {x for x, _ in keep}: continue
                        o0, o1 = pos_in[kk]; nt = o1 - o0; u = X['use'].pop(kk, torch.zeros(nt, device=DEV)); a_, b_ = S['spans'][kk]
                        lv = (S['ids'][a_:b_] == VTOK).nonzero().squeeze(1); uv = u[lv]
                        G = group(X['H23'].pop(kk)); G = sorted(G, key=lambda g: -float(uv[g].sum()))[:max(1, int(GCAP * (b_ - a_)))]
                        rep = torch.tensor([int(lv[g[uv[g].argmax()]]) for g in G], device=DEV)
                        X['G'].add([cache.layers[li].keys[0, :, o0 + rep].half().cpu() for li in FULL], [cache.layers[li].values[0, :, o0 + rep].half().cpu() for li in FULL],
                                   torch.tensor([float(uv[g].sum()) for g in G]), torch.tensor([len(g) for g in G]))
                    apply_keep(cache, win, keep, P); X['win'] = keep
                X['cache'] = cache
        t2 = time.time(); base = st[STREAMS[0]]['cache']
        cos_state = {s: [round(float(F.cosine_similarity(st[s]['cache'].layers[i].recurrent_states.float().flatten(), base.layers[i].recurrent_states.float().flatten(), dim=0)), 4)
                         for i in range(len(base.layers)) if i not in FULL] for s in STREAMS[1:]}
        mems = {s: st[s]['G'].mem(args.read) for s in STREAMS}
        rows = []
        for x in byv[v]:
            r = dict(uid=x['uid'], video=v, answer=x['answer'], duration=x.get('duration'), qtype=x.get('qtype'), res={})
            for s in STREAMS:
                mp = maxpos(S, nC - 1) + st[s]['sh']
                r['res'][f'{s}, store {args.read}'] = ask(S, st[s]['cache'], mems[s], mp, x['question'])
                r['res'][f'{s}, window only'] = ask(S, st[s]['cache'], None, mp, x['question'])
            rows.append(json.dumps(dict(r, kind='q')))
        for l in rows: fo.write(l + '\n')
        fo.write(json.dumps(dict(video=v, kind='rep', cos_visual_after_insert={s: round(float(np.mean(c)), 4) for s, c in cos_vis.items()},
                                 cos_visual_by_quarter={s: [round(float(np.mean(q)), 4) if len(q) else None for q in np.array_split(np.array(c), 4)] for s, c in cos_vis.items()},
                                 cos_deltanet_state=cos_state, caption_tokens_kept=st[STREAMS[3]]['ncap'], other_video=OTHER[v],
                                 mean_caption_tokens={s: round(float(np.mean(c)), 1) for s, c in captok.items()})) + '\n')
        fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, frames=T, sec_build=round(t1 - t0, 1), sec_stream=round(t2 - t1, 1), sec_q=round(time.time() - t2, 1),
                                 mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'chunks', nC, 'stream %.0fs q %.0fs mem %.1fGB' % (t2 - t1, time.time() - t2, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    del st, mems, S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)

