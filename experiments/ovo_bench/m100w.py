"""ovo-100: m99w.py with WeMM-Embedding-2B (2048-d) -> results/r100/tiles."""
"""ovo-99 (m90w.py on results/r99/data.json -> results/r99/tiles). ovo-90 WeMM-Embedding-9B fixed 30-s tiles of the long_train streams (from stream start, as ovo-83's LVBench tiles: [a, min(a+30, nC))).
Frames = the Qwen stream's frames (chunk k -> clip-local k+0, k+0.5 s); every frame resized to one size per stream, smart_resize(480, 640,
factor 32, min 4*32*32, max 256*32*32) (NExT-QA clips have mixed sizes; one tile can span several clips). Same encoder code and main setting
as ovo-83 tiles (official Wemm_Embedding_process_fn path, frame-bundle grid expansion, instruction 'Understand the content of the provided
video.'). Output results/r90/tiles/<stream>.npz (tiles, tile vectors fp16, kend = last chunk of each tile)."""
import os, sys, json, math, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--splits', default='heldout,train')
args = ap.parse_args()
import numpy as np, torch
from PIL import Image
from decord import VideoReader, cpu as dcpu
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MP = '/data/gpfs/projects/punim2888/models/WeMM-Embedding-2B'
VID = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/data/nextqa/NExTVideo'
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
    am = out['attention_mask']; last = out['input_ids'][torch.arange(am.shape[0]), am.sum(1) - 1]; assert bool((last == EMB_ID).all())
    out = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in out.items()}
    return model.embedding(**out).float().cpu()
def vconv(frames): return [{'role': 'user', 'content': [{'type': 'video', 'video': [Image.fromarray(f) for f in frames], **VK_MAIN}, {'type': 'text', 'text': INST_V}]}]
H, W = smart_resize(480, 640, factor=32, min_pixels=VK_MAIN['min_pixels'], max_pixels=VK_MAIN['max_pixels'])
def decode(o):
    out = []
    for sg in o['segs']:
        vr = VideoReader(f"{VID}/{sg['video']}.mp4", ctx=dcpu(0), width=W, height=H); fps = vr.get_avg_fps(); n = len(vr)
        idx = [min(n - 1, int(round((k + d) * fps))) for k in range(sg['la'], sg['lb']) for d in (0.0, 0.5)]
        out.append(np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0))
    F = np.concatenate(out, 0); assert len(F) == 2 * o['nC']; return F
DATA = json.load(open(f'{B}/results/r99/data.json')); DATA = [o for o in DATA if o['split'] in args.splits.split(',')]; OD = f'{B}/results/r100/tiles' + ('_smoke' if args.smoke else ''); os.makedirs(OD, exist_ok=True)
todo = [min(DATA, key=lambda o: o['nC'])] if args.smoke else DATA[args.part::args.nparts]
todo = [o for o in todo if not os.path.exists(f"{OD}/{o['stream']}.npz")]
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {0: EX.submit(decode, todo[0])} if todo else {}
print('part', args.part, 'streams', [o['stream'] for o in todo], 'frame size', (H, W), flush=True)
for j, o in enumerate(todo):
    t0 = time.time(); F = fut.pop(j).result(); tw = time.time() - t0
    if j + 1 < len(todo): fut[j + 1] = EX.submit(decode, todo[j + 1])
    nC = o['nC']; T = [(a, min(a + 30, nC)) for a in range(0, nC, 30)]
    if args.smoke: T = T[:6]
    t1 = time.time(); V = torch.cat([run([vconv(F[2 * a:2 * b])]) for a, b in T]); te = time.time() - t1
    if args.smoke:
        v2 = run([vconv(F[2 * T[0][0]:2 * T[0][1]])])[0]; print('CHECK tile repeat max|d|', float((v2 - V[0]).abs().max()), flush=True)
    np.savez(f"{OD}/{o['stream']}.tmp.npz", tiles=np.array(T), tile=V.numpy().astype(np.float16), kend=np.array([b - 1 for a, b in T]))
    os.replace(f"{OD}/{o['stream']}.tmp.npz", f"{OD}/{o['stream']}.npz")
    print(json.dumps(dict(stream=o['stream'], nC=nC, ntiles=len(T), decode_wait=round(tw, 1), encode=round(te, 1), per_tile=round(te / len(T), 2), gpu=torch.cuda.get_device_name(0))), flush=True)
    del F
print('ALL_DONE', flush=True)
