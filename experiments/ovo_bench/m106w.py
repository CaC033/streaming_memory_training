"""ovo-106: WeMM-Embedding-2B 30-s segment vectors of the 77 whole Vript videos with VideoMarathon questions (data/vmarathon/qa77.json) -> results/r106/tiles/<vid>.npz.
Segments [a, min(a+30, nC)) from 0 over the whole video (as LVBench); a full 30-s segment already encoded in ovo-104 (excerpts start at multiples of 30 s,
so their segments coincide) is copied from results/r104/tiles; the rest (incl. the last partial segment) is encoded here. Smoke: re-encodes 2 copied segments.
Same encoder path and main setting as ovo-100/101 tiles (instruction 'Understand the content of the provided video.', 2 fps, all 60 frames
of the segment, min_pixels 4*32*32, max_pixels 256*32*32, frame-bundle grid expansion). Frames from the 2-fps transcodes data/vript/v2
(frame 2k = k s, 2k+1 = k+0.5 s), each source video at its own smart_resize size. --streams train:N,val (first N train streams + all val)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--smoke', type=int, default=0)

args = ap.parse_args()
import numpy as np, torch
from PIL import Image
from decord import VideoReader, cpu as dcpu
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MP = '/data/gpfs/projects/punim2888/models/WeMM-Embedding-2B'; VD = f'{B}/data/vript'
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
QA = json.load(open(f'{B}/data/vmarathon/qa77.json'))
OLD = {}
for o in json.load(open(f'{VD}/streams.json')):
    f = f"{B}/results/r104/tiles/{o['stream']}.npz"
    if not os.path.exists(f): continue
    z = np.load(f); T = {tuple(map(int, ab)): j for j, ab in enumerate(z['tiles'])}
    for sg in o['segs']:
        for a in range(sg['la'], sg['lb'], 30): OLD[(sg['video'], a)] = z['tile'][T[(sg['k0'] + a - sg['la'], sg['k0'] + a - sg['la'] + 30)]]
OD = f'{B}/results/r106/tiles' + ('_smoke' if args.smoke else ''); os.makedirs(OD, exist_ok=True)
todo = [min([x for x in QA if any((x['vid'], a) in OLD for a in range(0, x['nC'] - 29, 30))], key=lambda x: x['nC'])] if args.smoke else QA[args.part::args.nparts]; todo = [x for x in todo if not os.path.exists(f"{OD}/{x['vid']}.npz")]
def dec(x): return decode(dict(segs=[dict(video=x['vid'], la=0, lb=x['nC'])]))[0]
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {0: EX.submit(dec, todo[0])} if todo else {}
print('part', args.part, 'videos', len(todo), 'reusable segments known', len(OLD), flush=True)
for j, x in enumerate(todo):
    t0 = time.time(); F = fut.pop(j).result(); tw = time.time() - t0
    if j + 1 < len(todo): fut[j + 1] = EX.submit(dec, todo[j + 1])
    nC = x['nC']; assert len(F) == 2 * nC; T = [(a, min(a + 30, nC)) for a in range(0, nC, 30)]; V = []; reused = []; t1 = time.time(); chk = []
    for a, b in T:
        if b - a == 30 and (x['vid'], a) in OLD:
            V.append(torch.from_numpy(OLD[(x['vid'], a)].astype(np.float32))[None]); reused.append(1)
            if args.smoke and len(chk) < 2: v2 = run([vconv(F[2 * a:2 * b])]); chk.append(float((v2 - V[-1]).abs().max()))
        else: V.append(run([vconv(F[2 * a:2 * b])])); reused.append(0)
    V = torch.cat(V); te = time.time() - t1
    if args.smoke: print('CHECK re-encoded copied segments max|d| (fp16 stored)', chk, flush=True)
    np.savez(f"{OD}/{x['vid']}.tmp.npz", tiles=np.array(T), tile=V.numpy().astype(np.float16), kend=np.array([b - 1 for a, b in T]), reused=np.array(reused))
    os.replace(f"{OD}/{x['vid']}.tmp.npz", f"{OD}/{x['vid']}.npz")
    print(json.dumps(dict(vid=x['vid'], nC=nC, ntiles=len(T), reused=int(sum(reused)), decode_wait=round(tw, 1), encode=round(te, 1), gpu=torch.cuda.get_device_name(0))), flush=True)
    del F
print('ALL_DONE', flush=True)
