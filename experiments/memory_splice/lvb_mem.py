"""LVBench (76 videos, 1114 MCQ, whole video streamed at 1 fps, 16 s chunks, 4K window, base model): does a general memory help at a fixed total
budget of 4096 stored tokens, where most details are necessarily lost? One stream per video (memory is NOT shown to later chunks, so the stream and
the raw-only baseline are those of the unchanged model); several writers are updated in parallel on the same evicted chunks.
Raw details: per-chunk equal quota of the top-10% later-use candidates (bounded). Conditions per question: window only, raw 4096, and for each
writer config: memory alone, memory + raw (4096 - memory tokens)."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=10); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]; os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc4 import *
from memc4 import _att
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; W = 4096; B = 4096; CH = 16
CFG = [('QA-only, 16 tokens x 4 units', 'runs/c6_time/ckpt.pt', 16, 4), ('reconstruction, 16 tokens x 4 units', 'runs/rec16/ckpt.pt', 16, 4),
       ('reconstruction, 16 tokens x 16 units', 'runs/rec16/ckpt.pt', 16, 16), ('reconstruction, 64 tokens x 4 units', 'runs/rec64/ckpt.pt', 64, 4),
       ('reconstruction, 64 tokens x 16 units', 'runs/rec64/ckpt.pt', 64, 16)]
WR = {}
for name, ck, m, K in CFG:
    st = torch.load(ck, map_location='cpu', weights_only=False); w = Writer4(m=m, K=K, route='time', merge='exact', span=2).to(DEV)
    print(name, w.load_state_dict(st['writer'], strict=False), flush=True); w.eval(); WR[name] = w
CAPS = sorted({B} | {B - m * K for _, _, m, K in CFG})
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
dur = json.load(open(f'{E}/lvb76_durations.json')); vids = sorted(byv, key=lambda v: -float(dur.get(v, 0)))
vids = [v for i, v in enumerate(vids) if i % args.nparts == args.part]
if args.limit: vids = vids[:args.limit]
done = set(json.loads(l)['video'] for l in open(args.out) if json.loads(l).get('kind') == 'video') if os.path.exists(args.out) else set(); fo = open(args.out, 'a')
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
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T)), T
def snapshot(cache): return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
def ask(S, cache, mem, mp, q):
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    try: lg, _ = answer(S, cache, mp, q)
    finally:
        for li in FULL:
            L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
        restore(cache, st)
    return lg[:4].float().log_softmax(0).cpu().numpy().round(4).tolist()
for v in vids:
    if v in done: continue
    t0 = time.time(); S, T = build_video(v); nC = len(S['spans']); P = S['P']; res = {x['uid']: {} for x in byv[v]}; seed_of(v)
    stores = {cp: RawStore(cp, 'chunk') for cp in CAPS}; banks = {nm: dict(items=[]) for nm in WR}
    with torch.no_grad():
        cache = fwd(S, 0, P, None); win = []; use = {}; Hs = {}
        for k in range(nC):
            a_, b_ = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; H = CAP['H']; Hs[k] = H; S['VC'].pop(k, None)
            win.append((k, b_ - a_)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + _att(queries(H, li, S['pos'][:, :, a_:b_], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]; pend = []
                for kk in gone:
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); tp = u.topk(max(1, round(0.10 * (o1 - o0)))); idx = tp.indices + o0
                    pend.append((kk, [cache.layers[li].keys[:, :, idx].clone() for li in FULL], [cache.layers[li].values[:, :, idx].clone() for li in FULL], tp.values))
                apply_keep(cache, win, keep, P); win = keep
                for kk, Kr, Vr, sv in pend:
                    Hk = Hs.pop(kk)
                    for nm, w in WR.items(): w.write(banks[nm], Hk, maxpos(S, kk), k); banks[nm].pop('relabel', None)
                    for stt in stores.values(): stt.add(Kr, Vr, sv, kk, kk)
        mp = maxpos(S, nC - 1); mems = {nm: WR[nm].kv(banks[nm]) for nm in WR}
        for x in byv[v]:
            q = x['question']; r = res[x['uid']]
            r['window only'] = ask(S, cache, None, mp, q); r[f'raw {B}'] = ask(S, cache, stores[B].kv(), mp, q)
            for nm, _, m, K in CFG:
                cap = B - m * K; r[f'{nm}: memory'] = ask(S, cache, mems[nm], mp, q)
                r[f'{nm}: memory + raw {cap}'] = ask(S, cache, catkv([mems[nm], stores[cap].kv()]), mp, q)
                if cap != B: r[f'raw {cap}'] = r.get(f'raw {cap}') or ask(S, cache, stores[cap].kv(), mp, q)
    for x in byv[v]: fo.write(json.dumps(dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res=res[x['uid']], kind='q')) + '\n')
    fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, sec=round(time.time() - t0, 1))) + '\n'); fo.flush(); print(v, nC, round(time.time() - t0, 1), flush=True)
    del S, cache, stores, mems, banks; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
