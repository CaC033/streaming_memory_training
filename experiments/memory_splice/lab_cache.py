"""Cache features for the segment-label module test.
Modes: bf (Breakfast, chunks encoded alone with the summary prompt), splice (NExT-QA splice streams, real streaming with 4K window + native state),
lvb (LVBench videos streamed whole), qbank (question token states).
Chunk features: layer-8 visual token states (output of layer 7, normalised by layer 8's input norm) and ViT output (layer 0), mean-pooled over groups of 8 tokens."""
import os, sys, json, time, math, copy, argparse, random
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--mode'); ap.add_argument('--out'); ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--samples', default='data/splice_test.json'); ap.add_argument('--train', action='store_true'); ap.add_argument('--ntrain', type=int, default=400)
ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096); ap.add_argument('--no_l0', action='store_true')
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
W = args.window; CH = 16; POOL = 8
HK = {'on': False, 'h': None}
def _post7(mod, a, kw, out):
    if HK['on']:
        h = out[0] if isinstance(out, (tuple, list)) else out
        HK['h'] = lm.layers[8].input_layernorm(h[0]).detach()
lm.layers[7].register_forward_hook(_post7, with_kwargs=True)
def pool(x):
    n = x.shape[0] // POOL * POOL; p = [x[:n].float().view(-1, POOL, x.shape[1]).mean(1)]
    if n < x.shape[0]: p.append(x[n:].float().mean(0, keepdim=True))
    return torch.cat(p).half().cpu()
def stream(S, last_chunk, asks=None, l0=True):
    """real streaming loop (as landmark.py); returns per-chunk pooled features and, at ask chunks, the evicted chunk ids"""
    P = S['P']; c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); win = []; evicted = set(); F8, F0, ev_at = [], [], {}
    with torch.no_grad():
        for k in range(last_chunk + 1):
            a, b = S['spans'][k]; m = S['ids'][a:b] == VTOK
            v0 = vis(S, k)
            if l0: F0.append(pool(v0))
            HK['on'] = True; cache = fwd(S, a, b, cache, [k]); HK['on'] = False; F8.append(pool(HK['h'][m])); S['VC'].pop(k, None)
            win.append((k, b - a)); keep = keep_recent(win, W)
            if len(keep) < len(win):
                ks = {x for x, _ in keep}; evicted |= {kk for kk, _ in win if kk not in ks}; apply_keep(cache, win, keep, P); win = keep
            if asks and k in asks: ev_at[k] = sorted(evicted)
    return F8, F0, ev_at
def coverage(s):
    vid_of = []
    for seg in s['segments']:
        n = len(np.arange(seg['start'] + 0.5, seg['end'], 1.0)); vid_of += [seg['video']] * n
    T = len(vid_of); chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]
    chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    out = []
    for c in chunks:
        cnt = {}
        for f in c: cnt[vid_of[f]] = cnt.get(vid_of[f], 0) + 1
        out.append({v: n / len(c) for v, n in cnt.items()})
    return out
PS = [int(x) for x in args.parts.replace(':', ',').split(',')]
if args.mode == 'splice':
    ALL = json.load(open(args.samples))
    if args.train:
        def post_len(x):
            i = [j for j, sg in enumerate(x['segments']) if sg['role'] == 'evidence'][0]; return sum(sg['end'] - sg['start'] for sg in x['segments'][i + 1:])
        ALL = [x for x in ALL if post_len(x) <= 240]
        random.Random(0).shuffle(ALL); ALL = ALL[:args.ntrain]
    samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]; recs = []
    for s in samples:
        t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); cov = coverage(s); assert len(cov) == nC, (len(cov), nC)
        rec = dict(qid=s['qid'], question=s['question'], type=s['type'], ev_chunks=S['ev_chunks'], cov=cov, segments=s['segments'])
        if args.train: last = nC - 1; asks = None
        else:
            asks = {}
            for d in [240, 480]:
                k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
                if k < nC: asks[k] = d
            last = max(asks) if asks else nC - 1
        F8, F0, ev_at = stream(S, last, asks, l0=True)
        rec.update(F8=F8, F0=F0, asks={str(d): dict(chunk=k, evicted=ev_at[k]) for k, d in (asks or {}).items()})
        recs.append(rec); print(s['qid'], nC, 'sec', round(time.time() - t0, 1), flush=True); torch.cuda.empty_cache()
    torch.save(recs, args.out)
elif args.mode == 'lvb':
    E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
    Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
    for x in Q: byv.setdefault(x['video'], []).append(x)
    vids = args.videos.split(':'); recs = []
    for v in vids:
        t0 = time.time(); vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
        idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
        arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr)
        chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]; chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
        content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
        tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False); pre, post = tmpl.split('@@Q@@')
        metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
        inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[c]) for c in chunks], video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
        inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16); del arr
        S = build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T)); nC = len(S['spans'])
        F8, _, ev_at = stream(S, nC - 1, {nC - 1: 0}, l0=False)
        recs.append(dict(video=v, T=T, chunk_times=[(c[0], c[-1] + 1) for c in chunks], F8=F8, evicted=ev_at[nC - 1], questions=byv[v]))
        print(v, nC, 'sec', round(time.time() - t0, 1), flush=True); torch.cuda.empty_cache()
    torch.save(recs, args.out)
elif args.mode == 'qbank':
    E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
    texts = set()
    for f in ['data/splice_train.json', 'data/splice_test.json']:
        for x in json.load(open(f)): texts.add(x['question'])
    for l in open(f'{E}/lvb_mcq76.jsonl'): texts.add(json.loads(l)['question'])
    out = {}
    with torch.no_grad():
        for t in sorted(texts):
            ids = torch.tensor(proc.tokenizer.encode(t, add_special_tokens=False), device=DEV)[None]
            HK['on'] = True; lm(input_ids=ids, use_cache=False); HK['on'] = False; out[t] = HK['h'].half().cpu()
    torch.save(out, args.out); print('questions', len(out))
elif args.mode == 'bf':
    import glob, pandas as pd
    BF = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/breakfast'
    t_sum = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': 'In summary, this part of the video shows'}]}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    IMEND = proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
    ann = pd.concat([pd.read_parquet(f) for f in glob.glob(BF + '/data/*.parquet')]); ann = ann[ann.camera == 'cam01'].drop_duplicates('video_path')
    LAB = {os.path.basename(r['video_path']).replace('.avi', ''): list(r['labels']) for _, r in ann.iterrows()}
    R = dict(vid=[], seg=[], cov=[], F8=[], F0=[], SUM=[])
    for p in sorted(glob.glob(f'{BF}/videos/*/cam01/*.avi')):
        v = os.path.basename(p).replace('.avi', ''); vr = VideoReader(p, ctx=cpu(0)); fps = vr.get_avg_fps(); n = len(vr)
        idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
        arr = torch.from_numpy(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2).float()
        arr = F.interpolate(arr, size=(240, 320), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy(); T = len(arr)
        for k, c0 in enumerate(range(0, T, CH)):
            c = list(range(c0, min(c0 + CH, T))); c = c[:len(c) - len(c) % 2]
            if len(c) < CH // 2: continue
            mv = VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord')
            inp = proc(text=[t_sum], videos=[np.ascontiguousarray(arr[c])], video_metadata=[mv], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to(DEV)
            with torch.no_grad(): o = model.model(**inp, output_hidden_states=True, use_cache=False)
            ids = inp['input_ids'][0]; vm = ids == VTOK; lastv = int(vm.nonzero().max()); e = lastv + 1 + int((ids[lastv + 1:] == IMEND).nonzero().min())
            h8 = lm.layers[8].input_layernorm(o.hidden_states[8][0])
            R['F8'].append(pool(h8[vm])); R['F0'].append(pool(o.hidden_states[0][0][vm])); R['SUM'].append(h8[e - 1].half().cpu())
            cov = {}
            for a_ in LAB.get(v, []):
                ov = max(0, min(a_['end'], (c[-1] + 1) * fps) - max(a_['start'], c[0] * fps))
                if ov > 0: cov[a_['label']] = cov.get(a_['label'], 0) + ov
            R['vid'].append(v); R['seg'].append(k); R['cov'].append(cov)
        print(v, T, len(R['vid']), flush=True)
    torch.save(R, args.out)
print('ALL_DONE', flush=True)
