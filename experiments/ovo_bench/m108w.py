"""ovo-108 (zero training): WeMM-Embedding-2B 60-s segment vectors [a, min(a+60, nC)) from 0 for (i) ovo-51's 20 LVBench videos (frames as ovo-101 m101w.py:
2 fps at k+0 / k+0.5 s from the source video, each video at its own smart_resize size) and (ii) the 60 VideoMarathon videos of ovo-106/107 (50 train with >= 10
questions + 10 val; frames from the 2-fps transcodes data/vript/v2 as m106w.py); plus the VideoMarathon multiple-choice texts with ovo-101's template:
question text = 'Find a video that contains the following visual content: ' + question, option text = same + ' ' + option. Encoder path and main setting as
ovo-101/106 (instruction 'Understand the content of the provided video.', all frames at 2 fps, min_pixels 4*32*32, max_pixels 256*32*32, frame-bundle grid
expansion). 30-s vectors are reused: LVBench results/r101/r83v/v/<vid>.npz 'tile', VideoMarathon results/r106/tiles/<vid>.npz 'tile'; LVBench texts reuse r83v 'tq'/'tqo'.
Smoke: one LVBench video and one VideoMarathon video; re-encodes two stored 30-s segments of each and the first stored VideoMarathon texts check."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args()
import numpy as np, torch
from PIL import Image
from decord import VideoReader, cpu as dcpu
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MP = '/data/gpfs/projects/punim2888/models/WeMM-Embedding-2B'; VD = f'{B}/data/vript'
from transformers import AutoModel, AutoProcessor
from qwen_vl_utils import process_vision_info, smart_resize
INST_V = 'Understand the content of the provided video.'; INST_Q = 'Find a video that contains the following visual content:'
VK_MAIN = dict(min_pixels=4 * 32 * 32, max_pixels=256 * 32 * 32, total_pixels=10 ** 10, sample_fps=2)
DEV = 'cuda'; proc = AutoProcessor.from_pretrained(MP, trust_remote_code=True); proc.tokenizer.padding_side = 'right'
model = AutoModel.from_pretrained(MP, trust_remote_code=True, dtype=torch.bfloat16).to(DEV).eval()
EMB_ID = proc.tokenizer.convert_tokens_to_ids('<embedding>'); GPU = torch.cuda.get_device_name(0)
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
    out = proc(**kw); g = out.get('video_grid_thw', None)
    if g is not None and bool(torch.any(g[:, 0] > 1)):
        e = torch.repeat_interleave(g, g[:, 0], dim=0); e[:, 0] = 1; out['video_grid_thw'] = e
    am = out['attention_mask']; last = out['input_ids'][torch.arange(am.shape[0]), am.sum(1) - 1]; assert bool((last == EMB_ID).all())
    out = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in out.items()}
    return model.embedding(**out).float().cpu()
def vconv(frames): return [{'role': 'user', 'content': [{'type': 'video', 'video': [Image.fromarray(f) for f in frames], **VK_MAIN}, {'type': 'text', 'text': INST_V}]}]
def tconv(t): return [{'role': 'user', 'content': [{'type': 'text', 'text': t}]}]
# LVBench (as m101w.py)
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
LV = json.load(open(f'{B}/data/qsel51.json'))['videos']; NC = {}
for v in LV:
    for r in map(json.loads, open(f'{B}/results/r79/v/{v}.jsonl')):
        if r['kind'] != 'q': NC[v] = r['nC']
def dec_lvb(v):
    x0 = next(x for x in QALL.values() if x['video_rel'] == v); h, w = smart_resize(x0['h'], x0['w'], factor=32, min_pixels=VK_MAIN['min_pixels'], max_pixels=VK_MAIN['max_pixels'])
    vr = VideoReader(x0['video'], ctx=dcpu(0), width=w, height=h); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round((k + d) * fps))) for k in range(NC[v]) for d in (0.0, 0.5)]
    return np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0)
# VideoMarathon (as m106w.py)
QA = {x['vid']: x for x in json.load(open(f'{B}/data/vmarathon/qa77.json'))}; QW = json.load(open(f'{B}/results/r107/qonly_train.json')); VM = sorted(QW)
def dec_vm(v):
    nC = QA[v]['nC']; vr0 = VideoReader(f"{VD}/v2/{v}.mp4", ctx=dcpu(0)); h, w = vr0[0].shape[:2]; n = len(vr0); del vr0
    H, W = smart_resize(h, w, factor=32, min_pixels=VK_MAIN['min_pixels'], max_pixels=VK_MAIN['max_pixels'])
    vr = VideoReader(f"{VD}/v2/{v}.mp4", ctx=dcpu(0), width=W, height=H); idx = [min(n - 1, 2 * k + d) for k in range(nC) for d in (0, 1)]
    return np.concatenate([vr.get_batch(idx[i:i + 240]).asnumpy() for i in range(0, len(idx), 240)], 0)
ITEMS = [('lvb', v, NC[v]) for v in LV] + [('vm', v, QA[v]['nC']) for v in VM]
if args.smoke: todo = [min([i for i in ITEMS if i[0] == 'lvb'], key=lambda i: i[2]), min([i for i in ITEMS if i[0] == 'vm'], key=lambda i: i[2])]
else:
    load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
    for it in sorted(ITEMS, key=lambda i: (-i[2], i[1])): j = int(np.argmin(load)); assign[j].append(it); load[j] += it[2]
    todo = assign[args.part]
OD = f'{B}/results/r108/enc' + ('_smoke' if args.smoke else ''); os.makedirs(OD, exist_ok=True)
todo = [it for it in todo if not os.path.exists(f'{OD}/{it[0]}_{it[1]}.npz')]
print('part', args.part, 'items', [(a, b, c) for a, b, c in todo], 'gpu', GPU, flush=True)
from concurrent.futures import ThreadPoolExecutor
dec = lambda it: dec_lvb(it[1]) if it[0] == 'lvb' else dec_vm(it[1])
EX = ThreadPoolExecutor(1); fut = {0: EX.submit(dec, todo[0])} if todo else {}
for j, it in enumerate(todo):
    ds, v, nC = it; t0 = time.time(); F = fut.pop(j).result(); tw = time.time() - t0
    if j + 1 < len(todo): fut[j + 1] = EX.submit(dec, todo[j + 1])
    assert len(F) == 2 * nC, (len(F), nC)
    T = [(a, min(a + 60, nC)) for a in range(0, nC, 60)]; t1 = time.time(); V = torch.cat([run([vconv(F[2 * a:2 * b])]) for a, b in T]); te = time.time() - t1
    sv = dict(tiles60=np.array(T), tile60=V.numpy().astype(np.float16)); info = dict(set=ds, vid=v, nC=nC, n60=len(T), decode_wait=round(tw, 1), encode60=round(te, 1), gpu=GPU)
    if ds == 'vm':
        x = QA[v]; recs = QW[v]['recs']; tq, tqo, nopt = [], [], []; t1 = time.time()
        for r_ in recs:
            q = x['questions'][r_['i']]; assert q['fmt'] == 'mc' and q['question'][:60] == r_['q60']; qs = q['question'].strip()
            tx = [f'{INST_Q} {qs}'] + [f'{INST_Q} {qs} {o}' for o in q['options']]; e = run([tconv(t) for t in tx]); tq.append(e[0]); tqo.append(e[1:]); nopt.append(len(q['options']))
        sv.update(qi=np.array([r_['i'] for r_ in recs]), gt=np.array([x['questions'][r_['i']]['gt'] for r_ in recs]), blind=np.array([r_['blind'] for r_ in recs]), nopt=np.array(nopt),
                  tq=torch.stack(tq).numpy().astype(np.float16) if tq else np.zeros((0, 2048), np.float16), tqo=torch.cat(tqo).numpy().astype(np.float16) if tqo else np.zeros((0, 2048), np.float16)); info['texts'] = round(time.time() - t1, 1); info['n_mc'] = len(recs)
    if args.smoke:
        z = np.load(f'{B}/results/r101/r83v/v/{v}.npz') if ds == 'lvb' else np.load(f'{B}/results/r106/tiles/{v}.npz'); chk = []
        for k in (0, 1):
            a, b = map(int, z['tiles'][k]); chk.append(float((run([vconv(F[2 * a:2 * b])])[0] - torch.from_numpy(z['tile'][k].astype(np.float32))).abs().max()))
        info['CHECK_30s_reencode_vs_stored_maxabs'] = chk; info['CHECK_30s_stored_absmax'] = float(np.abs(z['tile'][:2].astype(np.float32)).max())
        if ds == 'lvb':
            qi = int(z['qids'][0]); x = QALL[qi]; qs = x['question'].strip(); tx = [f'{INST_Q} {qs}'] + [f'{INST_Q} {qs} {o}' for o in x['options']]; e = run([tconv(t) for t in tx])
            info['CHECK_lvb_text_reencode_vs_stored_maxabs'] = [float((e[0] - torch.from_numpy(z['tq'][0].astype(np.float32))).abs().max()), float((e[1:] - torch.from_numpy(z['tqo'][0].astype(np.float32))).abs().max())]
            info['CHECK_text_sample'] = tx[1][:200]
    np.savez(f'{OD}/{ds}_{v}.tmp.npz', **sv); os.replace(f'{OD}/{ds}_{v}.tmp.npz', f'{OD}/{ds}_{v}.npz')
    info['gb_peak'] = round(torch.cuda.max_memory_allocated() / 1e9, 1); print('ENC', json.dumps(info), flush=True); del F
print('ALL_DONE', flush=True)
