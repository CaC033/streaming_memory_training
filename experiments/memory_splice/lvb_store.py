"""LVBench, streaming with a 4K window: does a training-free store of a few raw tokens per evicted chunk help on hour-long videos?
Whole video is streamed (1 fps, 16 s chunks, 320x240); all questions of the video are asked at the end."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096)
ap.add_argument('--no_full', action='store_true')
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
W = args.window; CH = 16; FRACS = [0.01, 0.02, 0.05]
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
    vids_ = [np.ascontiguousarray(arr[c]) for c in chunks]
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = proc(text=[pre], videos=vids_, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    inp = dict(inp); inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T)), T
def snapshot(cache):
    st = {}
    for i, L in enumerate(cache.layers):
        if i in FULL: st[i] = L.keys.shape[2]
        else: st[i] = (L.recurrent_states.clone(), L.conv_states.clone())
    return st
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
def ask(S, cache, mem, mp, q):
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    lg = answer(S, cache, mp, q)[0][:4].log_softmax(0).cpu().numpy().round(4).tolist()
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
    st2 = {i: (st[i] if i not in FULL else st[i]) for i in st}; restore(cache, st2); return lg
def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
for v in vids:
    if v in done: continue
    t0 = time.time(); S, T = build_video(v); nC = len(S['spans']); P = S['P']; t1 = time.time()
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = None if args.no_full else copy.deepcopy(c0); win = []; use = {}
    store = {f: [] for f in FRACS}; store_rand = []; g = torch.Generator(device=DEV).manual_seed(0)
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]
            if cA is not None: cA = fwd(S, a, b, cA, [k])
            CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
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
                    if kk not in {x for x, _ in keep}:
                        o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV))
                        order = u.topk(o1 - o0).indices
                        for f in FRACS:
                            idx = order[:max(1, round(f * (o1 - o0)))].sort().values + o0
                            store[f].append([(cache.layers[li].keys[:, :, idx].clone(), cache.layers[li].values[:, :, idx].clone()) for li in FULL])
                        idx = torch.randperm(o1 - o0, device=DEV, generator=g)[:max(1, round(0.05 * (o1 - o0)))].sort().values + o0
                        store_rand.append([(cache.layers[li].keys[:, :, idx].clone(), cache.layers[li].values[:, :, idx].clone()) for li in FULL])
                apply_keep(cache, win, keep, P); win = keep
        cat = lambda parts: None if not parts else [(torch.cat([p[i][0] for p in parts], 2), torch.cat([p[i][1] for p in parts], 2)) for i in range(len(FULL))]
        mems = {f'stored later-use {int(f * 100)}%': cat(store[f]) for f in FRACS}; mems['stored random 5%'] = cat(store_rand)
        mp = maxpos(S, nC - 1); t2 = time.time()
        for x in byv[v]:
            r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={})
            r['res']['window only'] = ask(S, cache, None, mp, x['question'])
            for name, m in mems.items(): r['res'][name] = ask(S, cache, m, mp, x['question'])
            if cA is not None: r['res']['full KV'] = ask(S, cA, None, mp, x['question'])
            r['n_mem'] = {k: (0 if m is None else int(m[0][0].shape[2])) for k, m in mems.items()}; r['n_full'] = int(cA.layers[FULL[0]].keys.shape[2]) if cA is not None else 0
            fo.write(json.dumps(dict(r, kind='q')) + '\n')
        fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, frames=T, sec_build=round(t1 - t0, 1), sec_stream=round(t2 - t1, 1), sec_q=round(time.time() - t2, 1), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'chunks', nC, 'build %.0fs stream %.0fs q %.0fs mem %.1fGB' % (t1 - t0, t2 - t1, time.time() - t2, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    del cache, cA, store, store_rand, mems, S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
