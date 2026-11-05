"""Evo-2 step 0: does the Gated DeltaNet state spectrum drift with stream length? LVBench, same stream as lvb_store (1 fps, 16 s chunks, 4K window).
Per GDN layer/head: singular values of the recurrent state (svdvals), recorded every 4 chunks (summary) and in full at fixed marks.
Fresh references: a state run from the prompt-only state over the 8 chunks (~2 min) ending at each mark.
Kill (pre-registered): median relative difference of sorted singular values between the 60-min carried state and the 2-min state < 10%."""
import os, json, time, copy, argparse, numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096)
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; W = args.window; CH = 16
def build_video(v):
    vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]; chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False); pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[c]) for c in chunks], video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T))
GDN = [i for i in range(len(lm.layers)) if i not in FULL]
def spectra(cache):   # [n_gdn, H, d] singular values, plus frobenius norms
    s = torch.stack([torch.linalg.svdvals(cache.layers[i].recurrent_states[0].float()) for i in GDN]); return s
MARKS = [2, 5, 10, 20, 30, 45, 60, 90, 120]
vids = args.videos.split(':') if args.videos else sorted({json.loads(l)['video'] for l in open(f'{E}/lvb_mcq76.jsonl')})
for v in vids:
    fo = f'{args.out}/{v}.npz'
    if os.path.exists(fo): continue
    t0 = time.time(); S = build_video(v); nC = len(S['spans']); P = S['P']
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); win = []; summ = []; full = {}; fresh = {}
    mark_chunk = {m: m * 60 // CH - 1 for m in MARKS if m * 60 // CH - 1 < nC}
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; cache = fwd(S, a, b, cache, [k])
            win.append((k, b - a)); keep = keep_recent(win, W)
            if len(keep) < len(win): apply_keep(cache, win, keep, P); win = keep
            if k % 4 == 3 or k == nC - 1:
                s = spectra(cache); summ.append(np.concatenate([[k], s.pow(2).sum(-1).sqrt().mean(1).cpu().numpy(), s[..., :8].mean(1).flatten().cpu().numpy()]))
            for m, mk in mark_chunk.items():
                if k == mk:
                    full[m] = spectra(cache).half().cpu().numpy()
                    cf = copy.deepcopy(c0)
                    for kk in range(max(0, mk - 7), mk + 1): cf = fwd(S, S['spans'][kk][0], S['spans'][kk][1], cf, [kk])
                    fresh[m] = spectra(cf).half().cpu().numpy(); del cf
            S['VC'].pop(k, None)
        full['end'] = spectra(cache).half().cpu().numpy()
    np.savez_compressed(fo, summ=np.array(summ, dtype=np.float32), marks=np.array(list(full.keys()), dtype=object), full=np.stack(list(full.values())),
                        fresh_marks=np.array(list(fresh.keys())), fresh=np.stack(list(fresh.values())), n_chunks=nC)
    print(v, nC, 'chunks', round(time.time() - t0), 's', flush=True)
    del cache, S, c0; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
