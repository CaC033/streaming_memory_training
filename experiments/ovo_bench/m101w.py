"""ovo-101 (c): m83.py unchanged except the encoder (WeMM-Embedding-2B, 2048-d)."""
"""ovo-83 (2026-11-06): WeMM-Embedding-9B segment vectors on ovo-51's 20 videos / 314 q. No training.
Per video: decode 2 fps frames (times k+0, k+0.5 s, as the Qwen main stream) at WeMM's per-frame size (<= 256*32*32 px);
encode (a) every 1-s clip (2 frames) -> per-second vectors; (b) 30-s tiles from 0 (main setting: 2 fps, all frames);
(c) each question's evidence segment (>=16 s, <=120 s) in the main setting and in the official MMEB eval setting
(1 fps, <=64 frames uniformly, total_pixels 8192*32*32); (d) same-video control segment (main); (e) other-video segments
requested by the previous video's questions (main); (f) texts: retrieval query for the question and for question + each option.
Preprocessing follows the official mmeb_v3_eval Wemm_Embedding_process_fn (frame list + qwen_vl_utils, frame-bundle grid expansion)."""
import os, sys, json, math, time, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--videos', default='')
ap.add_argument('--slowpath', type=int, default=0); ap.add_argument('--noexpand', type=int, default=0)
ap.add_argument('--bsec', type=int, default=32)
args = ap.parse_args()
import numpy as np, torch
from PIL import Image
from decord import VideoReader, cpu as dcpu
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MP = '/data/gpfs/projects/punim2888/models/WeMM-Embedding-2B'   # ovo-101: 2B encoder, everything else as ovo-83
if args.slowpath:   # as official _disable_qwen35_gdn_fast_path
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    for a in ('causal_conv1d_fn', 'causal_conv1d_update', 'chunk_gated_delta_rule', 'fused_recurrent_gated_delta_rule', 'FusedRMSNormGated'): setattr(mq, a, None)
    mq.is_fast_path_available = False
from transformers import AutoModel, AutoProcessor
from qwen_vl_utils import process_vision_info, smart_resize
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
SEL = json.load(open(f'{B}/data/qsel51.json')); VALL = SEL['videos']
Q79, NC = {}, {}
for v in VALL:
    for r in map(json.loads, open(f'{B}/results/r79/v/{v}.jsonl')):
        if r['kind'] == 'q': Q79[r['id']] = r
        else: NC[v] = r['nC']
qof = lambda v: sorted(i for i in Q79 if Q79[i]['video'] == v)
SEGMIN, SEGMAX, GAP, TILE = 16, 120, 30, 30
def seg_own(x, nC):
    a, b = float(x['ev_a']), float(x['ev_b']); lo, hi = min(a, b), max(a, b)
    s0 = max(0, min(nC - 1, int(math.floor(lo)))); s1 = max(s0 + 1, min(nC, int(math.ceil(hi)))); L = s1 - s0
    if L < SEGMIN and nC >= SEGMIN:
        c = (s0 + s1) / 2.0; s0 = max(0, min(nC - SEGMIN, int(round(c - SEGMIN / 2.0)))); s1 = s0 + SEGMIN
    elif L > SEGMAX:
        c = (s0 + s1) // 2; s0 = c - SEGMAX // 2; s1 = s0 + SEGMAX
    return s0, s1
def seg_ctrl(s0, s1, x, nC):
    L = s1 - s0; ea = int(math.floor(min(x['ev_a'], x['ev_b']))); eb = int(math.ceil(max(x['ev_a'], x['ev_b'])))
    for lo, hi in ((ea - GAP, eb + GAP), (s0 - GAP, s1 + GAP)):
        for j in range(400):
            t = (s0 + nC // 2 + j * 97) % (nC - L + 1)
            if t + L <= lo or t >= hi: return (t, t + L), int(lo == ea - GAP)
    return ((0, L) if s0 >= L else (nC - L, nC)), -1
PLAN = {}
for i, r in Q79.items():
    x = QALL[i]; v = r['video']; nC = NC[v]; o = seg_own(x, nC); cc, cfl = seg_ctrl(*o, x, nC)
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; L = o[1] - o[0]; assert NC[u] >= L; t0 = max(0, min(o[0], NC[u] - L))
    PLAN[i] = dict(own=o, ctrl=cc, ctrl_clear=cfl, oth_video=u, oth=(t0, t0 + L))
INST_V = 'Understand the content of the provided video.'; INST_Q = 'Find a video that contains the following visual content:'
VK_MAIN = dict(min_pixels=4 * 32 * 32, max_pixels=256 * 32 * 32, total_pixels=10 ** 10, sample_fps=2)
VK_OFF = dict(min_pixels=4 * 32 * 32, max_pixels=256 * 32 * 32, total_pixels=8192 * 32 * 32, sample_fps=1)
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
def tconv(t): return [{'role': 'user', 'content': [{'type': 'text', 'text': t}]}]
def off_frames(F, s0, s1):
    fr = F[2 * s0:2 * s1:2]
    if len(fr) > 64: fr = fr[np.linspace(0, len(fr) - 1, 64).round().astype(int)]
    return fr
def decode(v, ks=None):
    x0 = next(x for x in QALL.values() if x['video_rel'] == v); h, w = smart_resize(x0['h'], x0['w'], factor=32, min_pixels=VK_MAIN['min_pixels'], max_pixels=VK_MAIN['max_pixels'])
    vr = VideoReader(x0['video'], ctx=dcpu(0), width=w, height=h); fps = vr.get_avg_fps(); n = len(vr)
    ks = list(range(NC[v])) if ks is None else ks
    idx = [min(n - 1, int(round((k + d) * fps))) for k in ks for d in (0.0, 0.5)]
    return np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0), (h, w)
def qtexts(i):
    x = QALL[i]; q = x['question'].strip()
    return [f'{INST_Q} {q}'] + [f'{INST_Q} {q} {o}' for o in x['options']]
OD = os.path.abspath(args.outdir); os.makedirs(f'{OD}/v', exist_ok=True)
load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in sorted(VALL, key=lambda v: (-NC[v], v)): j = int(np.argmin(load)); assign[j].append(v); load[j] += NC[v]
vids = args.videos.split(',') if args.videos else ([min(VALL, key=lambda v: NC[v])] if args.smoke else assign[args.part])
def one_video(v, F, hw):
    t0 = time.time(); nC = NC[v]; tim = {}; qs = qof(v)
    prev = [i for i in Q79 if PLAN[i]['oth_video'] == v]
    if args.smoke: qs = qs[:args.smoke]; prev = sorted(prev)[:args.smoke]
    nsec = min(nC, 64) if args.smoke else nC
    t1 = time.time(); sec = []
    for a in range(0, nsec, args.bsec): sec.append(run([vconv(F[2 * k:2 * k + 2], VK_MAIN) for k in range(a, min(a + args.bsec, nsec))]))
    sec = torch.cat(sec); tim['sec'] = round(time.time() - t1, 1)
    tiles = [(a, min(a + TILE, nC)) for a in range(0, nC, TILE)]
    if args.smoke: tiles = tiles[:3]
    t1 = time.time(); til = torch.cat([run([vconv(F[2 * a:2 * b], VK_MAIN)]) for a, b in tiles]); tim['tiles'] = round(time.time() - t1, 1)
    t1 = time.time(); E = {k: [] for k in ('own2', 'own1', 'ctrl2', 'tq', 'tqo')}; nfr = []
    for i in qs:
        p = PLAN[i]; s0, s1 = p['own']
        E['own2'].append(run([vconv(F[2 * s0:2 * s1], VK_MAIN)])[0]); fo = off_frames(F, s0, s1); E['own1'].append(run([vconv(fo, VK_OFF)])[0])
        c0, c1 = p['ctrl']; E['ctrl2'].append(run([vconv(F[2 * c0:2 * c1], VK_MAIN)])[0])
        tv = run([tconv(t) for t in qtexts(i)]); E['tq'].append(tv[0]); E['tqo'].append(tv[1:]); nfr.append((2 * (s1 - s0), len(fo)))
    tim['questions'] = round(time.time() - t1, 1)
    t1 = time.time(); oth = [run([vconv(F[2 * PLAN[i]['oth'][0]:2 * PLAN[i]['oth'][1]], VK_MAIN)])[0] for i in prev]; tim['other_video'] = round(time.time() - t1, 1)
    h16 = lambda L: torch.stack(L).numpy().astype(np.float16) if len(L) else np.zeros((0, 4096), np.float16)
    np.savez(f'{OD}/v/{v}.npz.tmp.npz', qids=np.array(qs), sec=sec.numpy().astype(np.float16), tiles=np.array(tiles), tile=til.numpy().astype(np.float16),
             own=np.array([PLAN[i]['own'] for i in qs]), ctrl=np.array([PLAN[i]['ctrl'] for i in qs]), ctrl_clear=np.array([PLAN[i]['ctrl_clear'] for i in qs]), nframes=np.array(nfr),
             own2=h16(E['own2']), own1=h16(E['own1']), ctrl2=h16(E['ctrl2']), tq=h16(E['tq']), tqo=torch.stack(E['tqo']).numpy().astype(np.float16) if qs else np.zeros((0, 4, 4096), np.float16),
             oth_qids=np.array(prev), oth=np.array([PLAN[i]['oth'] for i in prev]), oth2=h16(oth))
    os.replace(f'{OD}/v/{v}.npz.tmp.npz', f'{OD}/v/{v}.npz')
    info = dict(video=v, nC=nC, hw=hw, sec=tim, total=round(time.time() - t0, 1), tokens=NTOK['n'], gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), nq=len(qs), noth=len(prev), smoke=args.smoke, slowpath=args.slowpath, noexpand=args.noexpand)
    json.dump(info, open(f'{OD}/v/{v}.info.json', 'w')); print(json.dumps(info), flush=True)
    NTOK['n'] = 0; torch.cuda.reset_peak_memory_stats()
    return sec, til, E
print('part', args.part, 'videos', vids, flush=True)
from concurrent.futures import ThreadPoolExecutor
todo = [v for v in vids if not os.path.exists(f'{OD}/v/{v}.npz')]
EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(decode, todo[0], list(range(min(NC[todo[0]], 400))) if args.smoke else None)} if todo else {}
for j, v in enumerate(todo):
    t1 = time.time(); F, hw = fut.pop(v).result(); print(v, 'decode wait', round(time.time() - t1, 1), 'frames', F.shape, flush=True)
    if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(decode, todo[j + 1])
    if args.smoke:   # smoke: decode only what is needed (first 400 s + question windows) -> fill a full-length array lazily
        need = sorted({k for i in qof(v)[:args.smoke] for s in (PLAN[i]['own'], PLAN[i]['ctrl']) for k in range(*s)} | {k for i in Q79 if PLAN[i]['oth_video'] == v and i in sorted(Q79)[:10**9] for k in range(*PLAN[i]['oth'])})
        Fx, _ = decode(v, need); Ff = np.zeros((2 * NC[v],) + F.shape[1:], np.uint8); Ff[:F.shape[0]] = F
        for a, k in enumerate(need): Ff[2 * k:2 * k + 2] = Fx[2 * a:2 * a + 2]
        F = Ff
    out = one_video(v, F, hw)
    if args.smoke:   # consistency checks
        s0, s1 = PLAN[qof(v)[0]]['own']; sec, til, E = out
        one = torch.cat([run([vconv(F[2 * k:2 * k + 2], VK_MAIN)]) for k in range(3)]); print('CHECK per-second batch vs single max|d|', float((one - sec[:3]).abs().max()), flush=True)
        tx = qtexts(qof(v)[0]); single = torch.cat([run([tconv(t)]) for t in tx]); print('CHECK text batch vs single max|d|', float((single[1:] - E['tqo'][0]).abs().max()), float((single[0] - E['tq'][0]).abs().max()), flush=True)
        print('CHECK question text sample:', tx[1][:300], flush=True)
        print('CHECK own seg frames main/official', 2 * (s1 - s0), len(off_frames(F, s0, s1)), flush=True)
        cs = lambda a, b: float((a * b).sum() / (a.norm() * b.norm()))
        print('CHECK cos own2-own1', cs(E['own2'][0], E['own1'][0]), 'own2-ctrl2', cs(E['own2'][0], E['ctrl2'][0]), 'own2-meansec(if in range)', flush=True)
        print('CHECK option scores own2', [round(cs(E['own2'][0], t), 4) for t in E['tqo'][0]], 'gt', Q79[qof(v)[0]]['gt'], flush=True)
    del F
print('ALL_DONE', flush=True)

