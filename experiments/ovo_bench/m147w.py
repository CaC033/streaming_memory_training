"""ovo-147 encode = m133w.py verbatim except: questions from results/r147/data/qa147.json (not data/vmt/qa_final.json), outputs
results/r147/tiles and results/r147/text; run with M111_SEL=results/r147/data/sel147.json. Original m133w docstring follows."""
"""ovo-133 (copy of m111w.py, only the two output directories changed to results/r147/tiles and results/r147/text). ovo-111: WeMM-Embedding-2B 30-s segment vectors [a, min(a+30, nC)) from 0 for the selected videos of data/vmt/sel.json (transcodes in data/vmt/v2, or
data/vript/v2 for the 77 Vript videos), same encoder path and main setting as m106w.py (instruction 'Understand the content of the provided video.',
2 fps, all frames of the segment, min_pixels 4*32*32, max_pixels 256*32*32, frame-bundle grid expansion) -> results/r147/tiles/<stem>.npz (tiles, tile, kend);
plus the multiple-choice texts of each selected video with the ovo-101 template (question text = 'Find a video that contains the following visual
content: ' + question, option text = same + ' ' + option) -> results/r147/text/<stem>.npz (ids, tq, tqo flat, nopt)."""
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

INST_Q = 'Find a video that contains the following visual content:'
def tconv(t): return [{'role': 'user', 'content': [{'type': 'text', 'text': t}]}]
@torch.inference_mode()
def run_text(texts):   # text-only path as m108w.py run() without vision inputs
    tx = [proc.apply_chat_template(tconv(t), tokenize=False, add_generation_prompt=False) for t in texts]
    out = proc(text=tx, padding=True, return_tensors='pt', truncation=True, max_length=8192)
    am = out['attention_mask']; last = out['input_ids'][torch.arange(am.shape[0]), am.sum(1) - 1]; assert bool((last == EMB_ID).all())
    return model.embedding(**{k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in out.items()}).float().cpu()
SEL = json.load(open(f'{B}/' + (os.environ.get('M111_SEL') or 'data/vmt/sel.json'))); QT = {}
for x in json.load(open(f'{B}/results/r147/data/qa147.json')): QT.setdefault(x['stem'], []).append(x)
def dec_path(p):
    vr0 = VideoReader(p, ctx=dcpu(0)); h, w = vr0[0].shape[:2]; n = len(vr0); del vr0
    H, W = smart_resize(h, w, factor=32, min_pixels=VK_MAIN['min_pixels'], max_pixels=VK_MAIN['max_pixels'])
    vr = VideoReader(p, ctx=dcpu(0), width=W, height=H); nC = n // 2; idx = [min(n - 1, 2 * k + d) for k in range(nC) for d in (0, 1)]
    return np.concatenate([vr.get_batch(idx[i:i + 240]).asnumpy() for i in range(0, len(idx), 240)], 0), nC
TD = f'{B}/results/r147/tiles' + ('_smoke' if args.smoke else ''); XD = f'{B}/results/r147/text' + ('_smoke' if args.smoke else ''); os.makedirs(TD, exist_ok=True); os.makedirs(XD, exist_ok=True)
SEL = sorted(SEL, key=lambda x: (-x['nC'], x['stem'])); load_ = [0] * max(1, args.nparts); asg = [[] for _ in range(max(1, args.nparts))]
for x in SEL: j_ = int(np.argmin(load_)); asg[j_].append(x); load_[j_] += x['nC'] if x['source'] != 'Panda-70M' else 1
todo = SEL[-2:] if args.smoke else asg[args.part]; todo = [x for x in todo if not os.path.exists(f"{TD}/{x['stem']}.npz") and not (x['source'] == 'Panda-70M' and (os.path.exists(f"{XD}/{x['stem']}.npz") or x['n_mc'] == 0))]
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {0: EX.submit(dec_path, todo[0]['path'])} if todo and todo[0]['source'] != 'Panda-70M' else {}
print('part', args.part, 'videos', len(todo), flush=True)
for j, x in enumerate(todo):
    if x['source'] == 'Panda-70M':   # 30-s vectors exist in results/r106/tiles (ovo-106); only the multiple-choice texts are encoded
        fut.pop(j, None)
        if j + 1 < len(todo) and todo[j + 1]['source'] != 'Panda-70M': fut[j + 1] = EX.submit(dec_path, todo[j + 1]['path'])
        F = None; nC = x['nC']; T = []; V = None
    else:
        t0 = time.time(); F, nC = fut.pop(j).result(); tw = time.time() - t0
        if j + 1 < len(todo) and todo[j + 1]['source'] != 'Panda-70M': fut[j + 1] = EX.submit(dec_path, todo[j + 1]['path'])
        T = [(a, min(a + 30, nC)) for a in range(0, nC, 30)]; t1 = time.time(); V = torch.cat([run([vconv(F[2 * a:2 * b])]) for a, b in T]); te = time.time() - t1
    mc = [q for q in QT.get(x['stem'], []) if q['fmt'] == 'mc']; t1 = time.time()
    if mc:
        tq, tqo, nopt = [], [], []
        for q in mc:
            e = run_text([f"{INST_Q} {q['question']}"] + [f"{INST_Q} {q['question']} {o}" for o in q['options']]); tq.append(e[0]); tqo.append(e[1:]); nopt.append(len(q['options']))
        np.savez(f"{XD}/{x['stem']}.tmp.npz", ids=np.array([q['id'] for q in mc]), tq=torch.stack(tq).numpy().astype(np.float16), tqo=torch.cat(tqo).numpy().astype(np.float16), nopt=np.array(nopt))
        os.replace(f"{XD}/{x['stem']}.tmp.npz", f"{XD}/{x['stem']}.npz")
    if V is not None:
        np.savez(f"{TD}/{x['stem']}.tmp.npz", tiles=np.array(T), tile=V.numpy().astype(np.float16), kend=np.array([b - 1 for a, b in T]), nC=nC)
        os.replace(f"{TD}/{x['stem']}.tmp.npz", f"{TD}/{x['stem']}.npz")
    else: tw = te = 0.0
    print(json.dumps(dict(stem=x['stem'], source=x['source'], nC=nC, ntiles=len(T), n_mc=len(mc), decode_wait=round(tw, 1), encode=round(te, 1), texts=round(time.time() - t1, 1), gpu=torch.cuda.get_device_name(0))), flush=True)
    del F
print('ALL_DONE', flush=True)
