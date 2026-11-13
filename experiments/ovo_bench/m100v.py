"""ovo-100: m92w.py with WeMM-Embedding-2B on ovo-51's 20 videos -> results/r100/lvbtiles (same 30-s tiles and keys as r83 tiles)."""
"""ovo-92 (a): WeMM-Embedding-9B 30-s tile vectors for the 83 LVBench videos not in results/r83 (ovo-83 main setting, unchanged):
2 fps frames at k+0, k+0.5 s for k < nC (nC = max nvis(realtime) of the video's questions, as the Qwen stream), each frame
smart_resize(h, w, factor 32, min 4*32*32, max 256*32*32), all frames of the tile; official Wemm_Embedding_process_fn path (frame list +
qwen_vl_utils, frame-bundle grid expansion); instruction 'Understand the content of the provided video.'; tiles [a, min(a+30, nC)) from 0.
Tiles of equal length are encoded in batches of --tb (no padding: same frame count and size). Output results/r92/tiles/<video>.npz
(tiles, tile fp16), same keys as results/r83/v."""
import os, sys, json, math, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--tb', type=int, default=4)
args = ap.parse_args()
import numpy as np, torch
from PIL import Image
from decord import VideoReader, cpu as dcpu
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MP = '/data/gpfs/projects/punim2888/models/WeMM-Embedding-2B'
from transformers import AutoModel, AutoProcessor
from qwen_vl_utils import process_vision_info, smart_resize
INST_V = 'Understand the content of the provided video.'; VK_MAIN = dict(min_pixels=4 * 32 * 32, max_pixels=256 * 32 * 32, total_pixels=10 ** 10, sample_fps=2)
DEV = 'cuda'; proc = AutoProcessor.from_pretrained(MP, trust_remote_code=True); proc.tokenizer.padding_side = 'right'
model = AutoModel.from_pretrained(MP, trust_remote_code=True, dtype=torch.bfloat16).to(DEV).eval()
EMB_ID = proc.tokenizer.convert_tokens_to_ids('<embedding>')
@torch.inference_mode()
def run(convs):
    texts = [proc.apply_chat_template(cv, tokenize=False, add_generation_prompt=False) for cv in convs]
    imgs, vids, vk = process_vision_info(convs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
    vids, metas = zip(*vids); vids, metas = list(vids), list(metas)
    kw = dict(text=texts, images=imgs, videos=vids, padding=True, return_tensors='pt', video_metadata=metas, truncation=False); kw.update(vk)
    out = proc(**kw); g = out.get('video_grid_thw', None)
    if g is not None and bool(torch.any(g[:, 0] > 1)):
        e = torch.repeat_interleave(g, g[:, 0], dim=0); e[:, 0] = 1; out['video_grid_thw'] = e
    am = out['attention_mask']; assert bool((am == 1).all()), 'padding inside a batch'
    last = out['input_ids'][torch.arange(am.shape[0]), am.sum(1) - 1]; assert bool((last == EMB_ID).all())
    out = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in out.items()}
    return model.embedding(**out).float().cpu()
def vconv(frames): return [{'role': 'user', 'content': [{'type': 'video', 'video': [Image.fromarray(f) for f in frames], **VK_MAIN}, {'type': 'text', 'text': INST_V}]}]
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
nvis = lambda t: max(1, int(math.floor(float(t) + 0.5 + 1e-6)))
NC, X0 = {}, {}
for x in QALL.values(): NC[x['video_rel']] = max(NC.get(x['video_rel'], 0), nvis(x['realtime'])); X0.setdefault(x['video_rel'], x)
S51 = set(json.load(open(f'{B}/data/qsel51.json'))['videos']); REST = sorted(S51)   # ovo-100: the 20 ovo-51 videos
load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in sorted(REST, key=lambda v: (-NC[v], v)): j = int(np.argmin(load)); assign[j].append(v); load[j] += NC[v]
def decode(v, nC):
    x0 = X0[v]; h, w = smart_resize(x0['h'], x0['w'], factor=32, min_pixels=VK_MAIN['min_pixels'], max_pixels=VK_MAIN['max_pixels'])
    vr = VideoReader(x0['video'], ctx=dcpu(0), width=w, height=h); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round((k + d) * fps))) for k in range(nC) for d in (0.0, 0.5)]
    return np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0), (h, w)
OD = f'{B}/results/r100/lvbtiles' + ('_smoke' if args.smoke else ''); os.makedirs(OD, exist_ok=True)
todo = [min(REST, key=lambda v: NC[v])] if args.smoke else assign[args.part]
todo = [v for v in todo if not os.path.exists(f'{OD}/{v}.npz')]
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {0: EX.submit(decode, todo[0], NC[todo[0]])} if todo else {}
print('part', args.part, 'videos', todo, flush=True)
for j, v in enumerate(todo):
    t0 = time.time(); F, hw = fut.pop(j).result(); tw = time.time() - t0
    if j + 1 < len(todo): fut[j + 1] = EX.submit(decode, todo[j + 1], NC[todo[j + 1]])
    nC = NC[v]; T = [(a, min(a + 30, nC)) for a in range(0, nC, 30)]
    if args.smoke: T = T[:9] + T[-1:]
    t1 = time.time(); V = [None] * len(T)
    full = [i for i, (a, b) in enumerate(T) if b - a == 30]; part_ = [i for i in range(len(T)) if i not in full]
    for s in range(0, len(full), args.tb):
        ix = full[s:s + args.tb]; out = run([vconv(F[2 * T[i][0]:2 * T[i][1]]) for i in ix])
        for i, o in zip(ix, out): V[i] = o
    for i in part_: V[i] = run([vconv(F[2 * T[i][0]:2 * T[i][1]])])[0]
    V = torch.stack(V); te = time.time() - t1
    if args.smoke:
        one = torch.stack([run([vconv(F[2 * T[i][0]:2 * T[i][1]])])[0] for i in full[:4]]); d = (one - V[full[:4]]).abs().max()
        cs = torch.nn.functional.cosine_similarity(one, V[full[:4]]).min()
        print('CHECK batch vs single max|d|', float(d), 'min cos', float(cs), 'norm', float(V[0].norm()), flush=True)
    np.savez(f'{OD}/{v}.tmp.npz', tiles=np.array(T), tile=V.numpy().astype(np.float16)); os.replace(f'{OD}/{v}.tmp.npz', f'{OD}/{v}.npz')
    print(json.dumps(dict(video=v, nC=nC, hw=hw, ntiles=len(T), decode_wait=round(tw, 1), encode=round(te, 1), per_tile=round(te / len(T), 3), gpu=torch.cuda.get_device_name(0))), flush=True)
    del F
print('ALL_DONE', flush=True)
