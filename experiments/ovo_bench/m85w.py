"""ovo-85 WeMM vectors for NExT-QA videos (test 1,000 + val 570). Same encoder code and main setting as ovo-83 own2:
2 fps frames at k+0, k+0.5 s for k < floor(n/fps), each frame <= 256*32*32 px (smart_resize factor 32), all frames, official
Wemm_Embedding_process_fn path (frame list + qwen_vl_utils, frame-bundle grid expansion), instruction 'Understand the content of the
provided video.'. One vector per window (video split into nW = ceil(nC/30) near-equal windows, boundaries round(i*nC/nW), each
encoded alone as ovo-83's 30-s tiles); per-second vectors (2 frames) for the 200 held-out videos."""
import os, sys, json, math, time, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--bsec', type=int, default=32)
args = ap.parse_args()
import numpy as np, torch
from PIL import Image
from decord import VideoReader, cpu as dcpu
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MP = '/data/gpfs/projects/punim2888/models/WeMM-Embedding-9B'
ND = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/data/nextqa/NExTVideo'
from transformers import AutoModel, AutoProcessor
from qwen_vl_utils import process_vision_info, smart_resize
SP = json.load(open(f'{B}/results/r85/split.json')); HELD = set(SP['held'])
ALLV = sorted(SP['test_videos'] + SP['val_videos'])
INST_V = 'Understand the content of the provided video.'
VK_MAIN = dict(min_pixels=4 * 32 * 32, max_pixels=256 * 32 * 32, total_pixels=10 ** 10, sample_fps=2)
DEV = 'cuda'
proc = AutoProcessor.from_pretrained(MP, trust_remote_code=True); proc.tokenizer.padding_side = 'right'
model = AutoModel.from_pretrained(MP, trust_remote_code=True, dtype=torch.bfloat16).to(DEV).eval()
EMB_ID = proc.tokenizer.convert_tokens_to_ids('<embedding>')
@torch.inference_mode()
def run(convs):   # as m83.run
    texts = [proc.apply_chat_template(cv, tokenize=False, add_generation_prompt=False) for cv in convs]
    imgs, vids, vk = process_vision_info(convs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
    metas = None
    if vids is not None: vids, metas = zip(*vids); vids, metas = list(vids), list(metas)
    kw = dict(text=texts, images=imgs, videos=vids, padding=True, return_tensors='pt')
    if metas is not None: kw['video_metadata'] = metas
    kw.update(vk); kw['truncation'] = False
    out = proc(**kw)
    g = out.get('video_grid_thw', None)
    if g is not None and bool(torch.any(g[:, 0] > 1)):
        e = torch.repeat_interleave(g, g[:, 0], dim=0); e[:, 0] = 1; out['video_grid_thw'] = e
    am = out['attention_mask']; last = out['input_ids'][torch.arange(am.shape[0]), am.sum(1) - 1]
    assert bool((last == EMB_ID).all()), ('last token not <embedding>', last.tolist())
    out = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in out.items()}
    return model.embedding(**out).float().cpu()
def vconv(frames): return [{'role': 'user', 'content': [{'type': 'video', 'video': [Image.fromarray(f) for f in frames], **VK_MAIN}, {'type': 'text', 'text': INST_V}]}]
def decode(v):
    vr0 = VideoReader(f'{ND}/{v}.mp4', ctx=dcpu(0)); h0, w0 = vr0[0].shape[:2]; del vr0
    h, w = smart_resize(h0, w0, factor=32, min_pixels=VK_MAIN['min_pixels'], max_pixels=VK_MAIN['max_pixels'])
    vr = VideoReader(f'{ND}/{v}.mp4', ctx=dcpu(0), width=w, height=h); fps = vr.get_avg_fps(); n = len(vr); nC = max(1, int(math.floor(n / fps + 1e-6)))
    idx = [min(n - 1, int(round((k + d) * fps))) for k in range(nC) for d in (0.0, 0.5)]
    return np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0), nC, (h, w)
vids = ALLV[args.part::args.nparts]
if args.smoke: vids = sorted(HELD)[:args.smoke]
out = args.out; os.makedirs(os.path.dirname(out), exist_ok=True)
D = dict(np.load(out, allow_pickle=False)) if os.path.exists(out) else {}
have = set(D['vids'].tolist()) if D else set()
res = {k: list(D.get(k, [])) for k in ('vids', 'nC', 'win_vid', 'win', 'wvec', 'sec_vid', 'sec')}
def save():
    np.savez(out + '.tmp.npz', vids=np.array(res['vids']), nC=np.array(res['nC']), win_vid=np.array(res['win_vid']), win=np.array(res['win']).reshape(-1, 2),
             wvec=np.array(res['wvec'], np.float16).reshape(-1, 4096), sec_vid=np.array(res['sec_vid']), sec=np.array(res['sec'], np.float16).reshape(-1, 4096)); os.replace(out + '.tmp.npz', out)
def windows(nC):
    nW = max(1, math.ceil(nC / 30)); b = [int(round(i * nC / nW)) for i in range(nW + 1)]; return [(b[i], b[i + 1]) for i in range(nW)]
from concurrent.futures import ThreadPoolExecutor
todo = [v for v in vids if v not in have]; print('part', args.part, 'todo', len(todo), 'of', len(vids), flush=True)
EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(decode, todo[0])} if todo else {}
T0 = time.time(); last = time.time()
for j, v in enumerate(todo):
    F, nC, hw = fut.pop(v).result()
    if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(decode, todo[j + 1])
    t1 = time.time(); W = windows(nC); wv = [run([vconv(F[2 * a:2 * b])])[0] for a, b in W]; tw = time.time() - t1
    res['vids'].append(v); res['nC'].append(nC)
    for (a, b), x in zip(W, wv): res['win_vid'].append(v); res['win'].append([a, b]); res['wvec'].append(x.numpy())
    w = wv[0]
    if v in HELD:
        sec = torch.cat([run([vconv(F[2 * k:2 * k + 2]) for k in range(a, min(a + args.bsec, nC))]) for a in range(0, nC, args.bsec)])
        for k in range(nC): res['sec_vid'].append(v); res['sec'].append(sec[k].numpy())
        if args.smoke and j == 0:
            one = torch.cat([run([vconv(F[2 * k:2 * k + 2])]) for k in range(3)]); print('CHECK per-second batch vs single max|d|', float((one - sec[:3]).abs().max()), flush=True)
            a, b = W[0]; w2 = run([vconv(F[2 * a:2 * b])])[0]; print('CHECK window repeat max|d|', float((w2 - w).abs().max()), 'norm', float(w.norm()), 'windows', W, flush=True)
            m = sec[a:b].mean(0); cs = float((w * m).sum() / (w.norm() * m.norm())); print('CHECK cos(window, mean per-second)', cs, flush=True)
    print(v, 'nC', nC, 'hw', hw, 'windows', len(W), 'win s', round(tw, 2), 'held', v in HELD, 'elapsed', round(time.time() - T0), flush=True)
    if time.time() - last > 300: save(); last = time.time()
save(); print('ALL_DONE', round(time.time() - T0), flush=True)
