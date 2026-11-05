"""ovo-31 (ideation 12, card 4 premise): per-second question-free visual features for all 103 LVBench videos.
Frames decoded exactly as ovo_stream6.build_cpu (2 fps, frames k and k+0.5 s form chunk k, each frame resized so a chunk has 98-112
visual tokens). The vision tower + merger (model.model.get_video_features, the embeddings the LLM receives) is run on batches of chunks.
Saved per video (results/r31/feat/<video>.npz): mean [nC, 4096] fp16 = mean merger embedding of chunk k; stats [nC, 4] fp32 =
(mean token L2 norm, std of token norms, norm of the mean of unit-normalised tokens, number of tokens). No question text is used."""
import os, sys, json, time, math, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--videos', default=''); ap.add_argument('--outdir', required=True)
ap.add_argument('--bs', type=int, default=64); ap.add_argument('--workers', type=int, default=2); ap.add_argument('--check', type=int, default=0)
args = ap.parse_args()
OD = os.path.abspath(args.outdir); os.makedirs(OD, exist_ok=True)
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc3 import *
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
Q = [json.loads(l) for l in open(f'{B}/data/lvb_full_stream.jsonl')]
byv = {}
for x in Q: byv.setdefault(x['video_rel'], []).append(x)
def nvis(t): return max(1, int(math.floor(float(t) + 1e-6)))    # ovo_stream6 align='chunk'
need = {v: max(nvis(x['realtime']) for x in qs) for v, qs in byv.items()}
if args.videos:
    vids = args.videos.split(',')
else:
    order = sorted(need, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
    for v in order:
        j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
    vids = assign[args.part]
TXT0 = 'The following is a video stream, shown in time order.'
def dims(w, h, lo=98, hi=112):
    best = None
    for hh in range(1, 64):
        for ww in range(1, 64):
            if lo <= hh * ww <= hi:
                key = (abs(math.log((ww / hh) / (w / h))), -hh * ww)
                if best is None or key < best[0]: best = (key, hh, ww)
    return best[2] * 32, best[1] * 32
def build_cpu(v):   # identical to ovo_stream6.build_cpu up to the processor call
    t0 = time.time(); qs = byv[v]; x0 = qs[0]; nC = need[v]; W_, H_ = dims(x0['w'], x0['h'])
    vr = VideoReader(x0['video'], ctx=dcpu(0), width=W_, height=H_); fps = vr.get_avg_fps(); n = len(vr)
    times = [k + d for k in range(nC) for d in (0.0, 0.5)]
    idx = [min(n - 1, int(round(t * fps))) for t in times]
    # memory-bounded: decode + preprocess in groups of G chunks (each chunk is its own processor 'video', so per-chunk pixels are identical
    # to the whole-video call in ovo_stream6.build_cpu); pixel values converted to bf16 per group
    G = 256; PV = []; GR = []
    for g0 in range(0, nC, G):
        g1 = min(nC, g0 + G); m = g1 - g0
        arr = vr.get_batch(idx[2 * g0:2 * g1]).asnumpy()
        content = [{'type': 'text', 'text': TXT0}] + [{'type': 'video'}] * m + [{'type': 'text', 'text': '@@Q@@'}]
        tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pre, post = tmpl.split('@@Q@@')
        metas = [VideoMetadata(total_num_frames=2 * nC + 1, fps=2.0, frames_indices=[2 * k, 2 * k + 1], duration=(2 * nC + 1) / 2.0, video_backend='decord') for k in range(g0, g1)]
        inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[2 * j:2 * j + 2]) for j in range(m)], video_metadata=metas, do_sample_frames=False,
                        size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
        PV.append(inp['pixel_values_videos'].to(torch.bfloat16)); GR.append(inp['video_grid_thw']); del arr, inp
    del vr; pv = torch.cat(PV, 0); grid = torch.cat(GR, 0); del PV
    return dict(pv=pv, grid=grid, nC=nC, wh=(W_, H_), dec=time.time() - t0)
@torch.no_grad()
def encode(Bc):
    pv, grid, nC = Bc['pv'], Bc['grid'], Bc['nC']; assert len(grid) == nC
    offs = np.cumsum([0] + grid.prod(-1).tolist()); mean = np.zeros((nC, 4096), np.float16); st = np.zeros((nC, 4), np.float32)
    for k0 in range(0, nC, args.bs):
        k1 = min(nC, k0 + args.bs)
        vo = model.model.get_video_features(pv[offs[k0]:offs[k1]].to(DEV), grid[k0:k1].to(DEV), return_dict=True)
        po = list(vo.pooler_output); assert len(po) == k1 - k0, (len(po), k1 - k0)
        for j, E in enumerate(po):
            E = E.float(); nr = E.norm(dim=-1)
            mean[k0 + j] = E.mean(0).cpu().numpy().astype(np.float16)
            st[k0 + j] = [float(nr.mean()), float(nr.std()), float(F.normalize(E, dim=-1).mean(0).norm()), float(len(E))]
    if args.check:   # batched vs the reference single-chunk path (memc.vis) on a few chunks
        for k in [0, nC // 2, nC - 1]:
            vo = model.model.get_video_features(pv[offs[k]:offs[k + 1]].to(DEV), grid[k:k + 1].to(DEV), return_dict=True)
            e = torch.cat(list(vo.pooler_output), 0).float().mean(0).cpu().numpy()
            print('check chunk', k, 'max|batched-single| %.4g' % np.abs(e - mean[k].astype(np.float32)).max(), 'cos %.6f' % (e @ mean[k].astype(np.float32) / np.linalg.norm(e) / np.linalg.norm(mean[k].astype(np.float32))), 'ntok', st[k, 3], flush=True)
    return mean, st
todo = [v for v in vids if not os.path.exists(f'{OD}/{v}.npz')]
print('videos', len(vids), 'todo', len(todo), flush=True)
ex = ThreadPoolExecutor(args.workers); fut = {}
def prefetch(j):   # keep up to `workers` videos decoding ahead
    for i in range(j, min(len(todo), j + args.workers)):
        if i not in fut and i >= j: fut[i] = ex.submit(build_cpu, todo[i])
prefetch(0)
for j, v in enumerate(todo):
    t0 = time.time(); Bc = fut.pop(j).result(); tw = time.time() - t0; prefetch(j + 1)
    t1 = time.time(); mean, st = encode(Bc); te = time.time() - t1
    np.savez(f'{OD}/{v}.tmp.npz', mean=mean, stats=st, wh=np.array(Bc['wh']))
    os.replace(f'{OD}/{v}.tmp.npz', f'{OD}/{v}.npz')
    print(j + 1, '/', len(todo), v, 'chunks', Bc['nC'], 'decode %.0fs wait %.0fs encode %.0fs' % (Bc['dec'], tw, te), 'tok/chunk %.0f-%.0f' % (st[:, 3].min(), st[:, 3].max()), flush=True)
    del Bc; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
