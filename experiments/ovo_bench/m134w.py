"""ovo-134 black clip: WeMM-Embedding-2B vector of a 30-s all-black clip (60 frames = 2 fps x 30 s, all pixels 0), encoded exactly as the LVBench 30-s
tiles results/r101/r83v/v/<vid>.npz 'tile' (m101w.py / m108w.py: instruction 'Understand the content of the provided video.', min_pixels 4*32*32,
max_pixels 256*32*32, sample_fps 2, frame-bundle grid expansion), once per distinct LVBench frame size (each video at its own smart_resize size).
Check: tile 0 of the shortest LVBench video is decoded and re-encoded the same way and compared with the stored tile.
Out: results/r134/black.npz {HxW: (2048,) float32}, results/r134/black.json {video: HxW key, checks}."""
import os, sys, json, time
import numpy as np, torch
from PIL import Image
from decord import VideoReader, cpu as dcpu
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MP = '/data/gpfs/projects/punim2888/models/WeMM-Embedding-2B'
from transformers import AutoModel, AutoProcessor
from qwen_vl_utils import process_vision_info, smart_resize
INST_V = 'Understand the content of the provided video.'
VK_MAIN = dict(min_pixels=4 * 32 * 32, max_pixels=256 * 32 * 32, total_pixels=10 ** 10, sample_fps=2)
DEV = 'cuda'; proc = AutoProcessor.from_pretrained(MP, trust_remote_code=True); proc.tokenizer.padding_side = 'right'
model = AutoModel.from_pretrained(MP, trust_remote_code=True, dtype=torch.bfloat16).to(DEV).eval()
EMB_ID = proc.tokenizer.convert_tokens_to_ids('<embedding>'); GPU = torch.cuda.get_device_name(0)
@torch.inference_mode()
def run(convs):   # m108w.run, verbatim
    texts = [proc.apply_chat_template(cv, tokenize=False, add_generation_prompt=False) for cv in convs]
    imgs, vids, vk = process_vision_info(convs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
    metas = None
    if vids is not None: vids, metas = zip(*vids); vids, metas = list(vids), list(metas)
    kw = dict(text=texts, images=imgs, videos=vids, padding=True, return_tensors='pt')
    if metas is not None: kw['video_metadata'] = metas
    kw.update(vk)
    if vids is not None: kw['truncation'] = False
    else: kw['truncation'] = True; kw['max_length'] = 8192
    out = proc(**kw); g = out.get('video_grid_thw', None)
    if g is not None and bool(torch.any(g[:, 0] > 1)):
        e = torch.repeat_interleave(g, g[:, 0], dim=0); e[:, 0] = 1; out['video_grid_thw'] = e
    am = out['attention_mask']; last = out['input_ids'][torch.arange(am.shape[0]), am.sum(1) - 1]; assert bool((last == EMB_ID).all())
    out = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in out.items()}
    return model.embedding(**out).float().cpu()
def vconv(frames): return [{'role': 'user', 'content': [{'type': 'video', 'video': [Image.fromarray(f) for f in frames], **VK_MAIN}, {'type': 'text', 'text': INST_V}]}]
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
LV = json.load(open(f'{B}/data/qsel51.json'))['videos']
HW = {}
for v in LV:
    x0 = next(x for x in QALL.values() if x['video_rel'] == v); HW[v] = smart_resize(x0['h'], x0['w'], factor=32, min_pixels=VK_MAIN['min_pixels'], max_pixels=VK_MAIN['max_pixels'])
OUT = {}; info = dict(gpu=GPU, job=os.environ.get('SLURM_JOB_ID', ''))
for hw in sorted(set(HW.values())):
    F = np.zeros((60, hw[0], hw[1], 3), np.uint8); OUT[f'{hw[0]}x{hw[1]}'] = run([vconv(F)])[0].numpy().astype(np.float32)
# check: re-encode stored tile 0 of the shortest video
NT = {v: len(np.load(f'{B}/results/r101/r83v/v/{v}.npz')['tiles']) for v in LV}; v = min(LV, key=lambda v: NT[v]); z = np.load(f'{B}/results/r101/r83v/v/{v}.npz')
a, b = map(int, z['tiles'][0]); x0 = next(x for x in QALL.values() if x['video_rel'] == v); h, w = HW[v]
vr = VideoReader(x0['video'], ctx=dcpu(0), width=w, height=h); fps = vr.get_avg_fps(); n = len(vr)
idx = [min(n - 1, int(round((k + d) * fps))) for k in range(a, b) for d in (0.0, 0.5)]; F = vr.get_batch(idx).asnumpy()
e = run([vconv(F)])[0]; st = torch.from_numpy(z['tile'][0].astype(np.float32))
info['CHECK_video'] = v; info['CHECK_tile0_reencode_vs_stored_maxabs'] = float((e - st).abs().max()); info['CHECK_stored_absmax'] = float(st.abs().max())
info['CHECK_cos_reencode_stored'] = float(torch.nn.functional.cosine_similarity(e, st, dim=0))
T = np.stack([z['tile'][k].astype(np.float32) for k in range(len(z['tile']))]); kb = f'{h}x{w}'
info['black_cos_to_tiles_of_check_video_mean_max'] = [float((T @ OUT[kb] / (np.linalg.norm(T, axis=1) * np.linalg.norm(OUT[kb]))).mean()), float((T @ OUT[kb] / (np.linalg.norm(T, axis=1) * np.linalg.norm(OUT[kb]))).max())]
info['black_norms'] = {k: float(np.linalg.norm(x)) for k, x in OUT.items()}; info['tile_norm_mean'] = float(np.linalg.norm(T, axis=1).mean())
os.makedirs(f'{B}/results/r134', exist_ok=True); np.savez(f'{B}/results/r134/black.npz', **OUT)
json.dump(dict(video_key={v: f'{HW[v][0]}x{HW[v][1]}' for v in LV}, info=info), open(f'{B}/results/r134/black.json', 'w'), indent=1)
print('CHECK', json.dumps(info), flush=True); print('ALL_DONE134W', flush=True)
