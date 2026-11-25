"""ovo-153 (c): m152w.py on Video-MME, all 900 videos (data/videomme/vmme_stream.jsonl);
output results/r153/tiles/<videoID>.npz."""
"""ovo-152 (c): m149w.py with the OVO-Bench question file (data/ovo_mcq_rtbt.jsonl, backward + real-time, 1,468 MC on 512 videos); tiles up to the
last question time of each video; output results/r153/tiles/<video_rel with / -> __>.npz. Everything else m149w verbatim."""
"""ovo-149 (c): WeMM-Embedding-2B 30-s tiles only, for the LVBench videos that results/r101/r83v/v does not cover. Code = m101w.py (ovo-101) verbatim for
the encoder, run(), vconv() and decode() (2 fps frames at k+0 / k+0.5 s, WeMM per-frame size <= 256*32*32, instruction 'Understand the content of the provided
video.', VK_MAIN, frame-bundle grid expansion); tiles [a, min(a+30, nC)) from 0. nC = max nvis(realtime) over the video's questions (= m130 need[v] = Vid.nC).
Only 'tiles' and 'tile' are saved -> results/r149/tiles/<v>.npz. [ovo-152: OVO-Bench copy, see header] --smoke 1: re-encode the first 3 tiles of 1FsiZgGZU70 and compare with r83v."""
import os, sys, json, math, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--slowpath', type=int, default=0); ap.add_argument('--noexpand', type=int, default=0)
args = ap.parse_args()
import numpy as np, torch
from PIL import Image
from decord import VideoReader, cpu as dcpu
B = os.environ.get('SMT_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT') + '/experiments/ovo_bench'; MP = os.environ.get('WEMM_MODEL', '/data/gpfs/projects/punim2888/models/WeMM-Embedding-2B')   # SMT_ROOT: repo root; WEMM_MODEL: tencent/WeMM-Embedding-2B
from transformers import AutoModel, AutoProcessor
from qwen_vl_utils import process_vision_info, smart_resize
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/videomme/vmme_stream.jsonl'))}
def nvis(t): return max(1, int(math.floor(float(t) + 0.5 + 1e-6)))
VAL = sorted({x['video_rel'] for x in QALL.values()}); NC = {v: max(nvis(x['realtime']) for x in QALL.values() if x['video_rel'] == v) for v in VAL}
OLD = os.path.join(B, 'results/r101/r83v/v'); TILE = 30
INST_V = 'Understand the content of the provided video.'
VK_MAIN = dict(min_pixels=4 * 32 * 32, max_pixels=256 * 32 * 32, total_pixels=10 ** 10, sample_fps=2)
DEV = 'cuda'
proc = AutoProcessor.from_pretrained(MP, trust_remote_code=True); proc.tokenizer.padding_side = 'right'
model = AutoModel.from_pretrained(MP, trust_remote_code=True, dtype=torch.bfloat16).to(DEV).eval()
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
print('fast path available:', getattr(mq, 'is_fast_path_available', None), 'slowpath arg', args.slowpath, 'attn', model.config._attn_implementation if hasattr(model.config, '_attn_implementation') else None, flush=True)
print('deltanet kernel:', model.model.language_model.layers[0].linear_attn.chunk_gated_delta_rule.__module__, flush=True)
EMB_ID = proc.tokenizer.convert_tokens_to_ids('<embedding>'); NTOK = {'n': 0}
@torch.inference_mode()
def run(convs):
    texts = [proc.apply_chat_template(cv, tokenize=False, add_generation_prompt=False) for cv in convs]
    imgs, vids, vk = process_vision_info(convs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
    metas = None
    if vids is not None: vids, metas = zip(*vids); vids, metas = list(vids), list(metas)
    kw = dict(text=texts, images=imgs, videos=vids, padding=True, return_tensors='pt')
    if metas is not None: kw['video_metadata'] = metas
    kw.update(vk)
    if vids is not None: kw['truncation'] = False
    else: kw['truncation'] = True; kw['max_length'] = 8192
    out = proc(**kw)
    g = out.get('video_grid_thw', None)
    if g is not None and not args.noexpand and bool(torch.any(g[:, 0] > 1)):
        e = torch.repeat_interleave(g, g[:, 0], dim=0); e[:, 0] = 1; out['video_grid_thw'] = e
    am = out['attention_mask']; last = out['input_ids'][torch.arange(am.shape[0]), am.sum(1) - 1]
    assert bool((last == EMB_ID).all()), ('last token not <embedding>', last.tolist())
    NTOK['n'] += int(am.sum())
    out = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in out.items()}
    return model.embedding(**out).float().cpu()
def vconv(frames, vk): return [{'role': 'user', 'content': [{'type': 'video', 'video': [Image.fromarray(f) for f in frames], **vk}, {'type': 'text', 'text': INST_V}]}]
def decode(v, ks=None):
    x0 = next(x for x in QALL.values() if x['video_rel'] == v); h, w = smart_resize(x0['h'], x0['w'], factor=32, min_pixels=VK_MAIN['min_pixels'], max_pixels=VK_MAIN['max_pixels'])
    vr = VideoReader(x0['video'], ctx=dcpu(0), width=w, height=h); fps = vr.get_avg_fps(); n = len(vr)
    ks = list(range(NC[v])) if ks is None else ks
    idx = [min(n - 1, int(round((k + d) * fps))) for k in ks for d in (0.0, 0.5)]
    return np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0), (h, w)
OD = f'{B}/results/r153/tiles'; STEM = lambda v: v
if args.smoke:
    v = '1FsiZgGZU70'; z = np.load(f'{OLD}/{v}.npz'); F, hw = decode(v, list(range(90)))
    til = torch.cat([run([vconv(F[2 * a:2 * b], VK_MAIN)]) for a, b in [(0, 30), (30, 60), (60, 90)]]).numpy().astype(np.float16)
    ref = z['tile'][:3]; t32 = til.astype(np.float32); r32 = ref.astype(np.float32)
    cs = [float(t32[j] @ r32[j] / np.linalg.norm(t32[j]) / np.linalg.norm(r32[j])) for j in range(3)]
    print('SMOKE', json.dumps(dict(video=v, n_ref_tiles=len(z['tile']), nC=NC[v], tiles_ref_first=z['tiles'][:3].tolist(), bitwise=bool(np.array_equal(til, ref)), maxdiff=float(np.abs(t32 - r32).max()), cos_min=min(cs))), flush=True); sys.exit(0)
todo_all = list(VAL)
load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in sorted(todo_all, key=lambda v: (-NC[v], v)): j = int(np.argmin(load)); assign[j].append(v); load[j] += NC[v]
todo = [v for v in assign[args.part] if not os.path.exists(f'{OD}/{STEM(v)}.npz')]; print('part', args.part, 'videos', len(todo), 'seconds', sum(NC[v] for v in todo), flush=True)
for v in todo:
    t0 = time.time(); F, hw = decode(v); nC = NC[v]; tiles = [(a, min(a + TILE, nC)) for a in range(0, nC, TILE)]
    til = torch.cat([run([vconv(F[2 * a:2 * b], VK_MAIN)]) for a, b in tiles]); del F
    np.savez(f'{OD}/{STEM(v)}.npz.tmp.npz', tiles=np.array(tiles), tile=til.numpy().astype(np.float16)); os.replace(f'{OD}/{STEM(v)}.npz.tmp.npz', f'{OD}/{STEM(v)}.npz')
    print(json.dumps(dict(video=v, nC=nC, hw=list(hw), n_tiles=len(tiles), sec=round(time.time() - t0, 1), gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)
print('ALL_DONE153W', flush=True)
