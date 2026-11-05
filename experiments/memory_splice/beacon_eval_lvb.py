"""Beacon memory evaluation on LVBench (whole video streamed, 1 fps, 16 s chunks, 4K window, questions at the end; raw store = global top-4096
evicted tokens by later-use)."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--ckpt', default='results/beacon/final.pt')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
from beacon_core import *
from decord import VideoReader, cpu
os.makedirs(os.path.dirname(args.out), exist_ok=True)
ck = torch.load(args.ckpt, weights_only=False); load_lora(ck['lora']); BEMB.data.copy_(ck['bemb'].to(DEV))
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; W = 4096; B = 4096; CH = 16
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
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
prev = None
for v in args.videos.split(':'):
    if v in done: continue
    t0 = time.time(); S, T = build_video(v); nC = len(S['spans']); P = S['P']
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); win = []; use = {}; cpu_kv = {}; scores = {}; BT, BU = {}, {}
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
            BT[k] = [(x.cpu(), y.cpu()) for x, y in beacon_forward(cache, maxpos(S, k), trained=True)]; BU[k] = [(x.cpu(), y.cpu()) for x, y in beacon_forward(cache, maxpos(S, k), trained=False)]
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
                    o0, o1 = pos_in[kk]; scores[kk] = use.pop(kk, torch.zeros(o1 - o0, device=DEV)).cpu()
                    cpu_kv[kk] = [(cache.layers[li].keys[:, :, o0:o1].cpu(), cache.layers[li].values[:, :, o0:o1].cpu()) for li in FULL]
                apply_keep(cache, win, keep, P); win = keep
        mp = maxpos(S, nC - 1); t2 = time.time(); ks = sorted(cpu_kv)
        allsc = torch.cat([scores[kk] for kk in ks]); owner = torch.cat([torch.full((len(scores[kk]),), kk) for kk in ks]); pos = torch.cat([torch.arange(len(scores[kk])) for kk in ks])
        def pick(nb):
            if nb <= 0: return None
            top = allsc.topk(min(nb, len(allsc))).indices; parts = []
            for kk in ks:
                sel = pos[top[owner[top] == kk]].sort().values
                if len(sel): parts.append([(K[:, :, sel].to(DEV), V[:, :, sel].to(DEV)) for K, V in cpu_kv[kk]])
            return catkv(parts)
        g = lambda D_: catkv([[(x.to(DEV), y.to(DEV)) for x, y in D_[kk]] for kk in ks])
        bt, bu = g(BT), g(BU); nb = int(bt[0][0].shape[2]); R4 = pick(B)
        mems = {'raw 4096': R4, 'raw 4096 + beacons (trained)': catkv([R4, bt]), 'raw 4096 + beacons (untrained)': catkv([R4, bu]),
                'beacons only (trained)': bt, 'beacons only (untrained)': bu, 'raw later-use, same count as beacons': pick(nb), 'budget 4096: beacons + raw': catkv([pick(B - nb), bt])}
        if prev is not None: mems['raw 4096 + beacons of another video'] = catkv([R4, [(x.to(DEV), y.to(DEV)) for x, y in prev]])
        for x in byv[v]:
            r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={}, diag={})
            r['res']['window only'] = ask(S, cache, None, mp, x['question'])[0][:4].float().log_softmax(0).cpu().numpy().round(4).tolist()
            for nm, mem in mems.items():
                r['res'][nm] = ask(S, cache, mem, mp, x['question'])[0][:4].float().log_softmax(0).cpu().numpy().round(4).tolist(); r['diag'][nm] = dict(n=0 if mem is None else int(mem[0][0].shape[2]))
            fo.write(json.dumps(dict(r, kind='q')) + '\n')
        prev = [(x.cpu(), y.cpu()) for x, y in bt]
        fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, beacons=nb, sec_stream=round(t2 - t0, 1), sec_q=round(time.time() - t2, 1), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'chunks', nC, 'beacons', nb, 'stream %.0fs q %.0fs' % (t2 - t0, time.time() - t2), flush=True)
    del cache, cpu_kv, mems, S, BT, BU; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
