"""t002 step 1 (GPU) = m104w.py (ovo-104 encoder) with paths from arguments / environment: WeMM-Embedding-2B 30-s segment vectors of the Vript
streams (T002_DATA/streams.json) -> <out>/<stream>.npz (default out = $T002_DATA/tiles; only streams whose file is missing are encoded).
Same encoder path and main setting as ovo-100/101 tiles (instruction 'Understand the content of the provided video.', 2 fps, all 60 frames
of the segment, min_pixels 4*32*32, max_pixels 256*32*32, frame-bundle grid expansion). Frames from the 2-fps transcodes T002_DATA/videos/v2
(frame 2k = k s, 2k+1 = k+0.5 s; made by transcode.py), each source video at its own smart_resize size.
Streams: the first --ntrain training streams (default all) + all validation streams, split over jobs with --part/--nparts (p::n);
--streams a,b,c encodes exactly these streams instead. npz fields: tiles (n, 2) segment spans in stream seconds, tile (n, 2048) float16, kend.
Environment: WEMM_PATH, T002_DATA."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--ntrain', type=int, default=10 ** 9); ap.add_argument('--streams', default=''); ap.add_argument('--out', default='')
args = ap.parse_args()
import numpy as np, torch
from PIL import Image
from decord import VideoReader, cpu as dcpu
DROOT = os.environ['T002_DATA']; MP = os.environ['WEMM_PATH']; VD = f'{DROOT}/videos'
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
def decode(o):
    out = []
    for sg in o['segs']:
        vr0 = VideoReader(f"{VD}/v2/{sg['video']}.mp4", ctx=dcpu(0)); h, w = vr0[0].shape[:2]; n = len(vr0); del vr0
        H, W = smart_resize(h, w, factor=32, min_pixels=VK_MAIN['min_pixels'], max_pixels=VK_MAIN['max_pixels'])
        vr = VideoReader(f"{VD}/v2/{sg['video']}.mp4", ctx=dcpu(0), width=W, height=H)
        idx = [min(n - 1, 2 * k + d) for k in range(sg['la'], sg['lb']) for d in (0, 1)]
        out.append([vr.get_batch(idx[i:i + 240]).asnumpy() for i in range(0, len(idx), 240)])
    return [np.concatenate(x, 0) for x in out]
ST = json.load(open(f'{DROOT}/streams.json')); DATA = [o for o in ST if o['split'] == 'train'][:args.ntrain] + [o for o in ST if o['split'] == 'val']
if args.streams: DATA = [o for o in ST if o['stream'] in set(args.streams.split(','))]
OD = (args.out or os.environ.get('T002_TILES', f'{DROOT}/tiles')) + ('_smoke' if args.smoke else ''); os.makedirs(OD, exist_ok=True)
todo = DATA[:1] if args.smoke else DATA[args.part::args.nparts]; todo = [o for o in todo if not os.path.exists(f"{OD}/{o['stream']}.npz")]
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {0: EX.submit(decode, todo[0])} if todo else {}
print('part', args.part, 'streams', len(todo), flush=True)
for j, o in enumerate(todo):
    t0 = time.time(); FS = fut.pop(j).result(); tw = time.time() - t0
    if j + 1 < len(todo): fut[j + 1] = EX.submit(decode, todo[j + 1])
    V = []; t1 = time.time()
    for sg, F in zip(o['segs'], FS):
        assert len(F) == 2 * (sg['lb'] - sg['la'])
        for a in range(0, sg['lb'] - sg['la'], 30): V.append(run([vconv(F[2 * a:2 * a + 60])]))
        if args.smoke and len(V) >= 6: break
    V = torch.cat(V); te = time.time() - t1
    if args.smoke:
        v2 = run([vconv(FS[0][0:60])])[0]; print('CHECK tile repeat max|d|', float((v2 - V[0]).abs().max()), flush=True); o = dict(o, tiles=o['tiles'][:len(V)], kend=o['kend'][:len(V)])
    assert len(V) == len(o['tiles'])
    np.savez(f"{OD}/{o['stream']}.tmp.npz", tiles=np.array(o['tiles']), tile=V.numpy().astype(np.float16), kend=np.array(o['kend']))
    os.replace(f"{OD}/{o['stream']}.tmp.npz", f"{OD}/{o['stream']}.npz")
    print(json.dumps(dict(stream=o['stream'], nC=o['nC'], ntiles=len(V), decode_wait=round(tw, 1), encode=round(te, 1), per_tile=round(te / len(V), 2), gpu=torch.cuda.get_device_name(0))), flush=True)
    del FS
print('ALL_DONE', flush=True)
