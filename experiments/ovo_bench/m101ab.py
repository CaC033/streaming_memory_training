"""ovo-101 (a)+(b) on Qwen3.5-2B (MEMC_MODEL), ovo-51's 20 LVBench videos / 314 q, no training, same prompt and answer suffix as ovo-100
(stream prompt 'The following is a video stream, shown in time order.', question + options + "\\nAnswer with the option's letter from the
given choices directly.", 4 letter scores at the last token).
(a) evidence clip only, as ms-38 (memory_splice/lvb_evonly.py): interval [ev_a - 5, ev_b + 5] s (at least 4 s), frames at the interval's
    sampling times (t0 + 0.5/fps + i/fps), 16-s chunks, absolute timestamps in the video metadata; 1 fps at 320x240, and for spans <= 120 s
    also 2 fps at 448x336. Plus question only (prompt prefix, no video, question right after the prompt) = qonly_text;
    ovo-100's q-only (question at the stream end position) is reused from results/r100/s1lvb.
(b) uniform sampling over the whole video: N frames = N/2 one-second chunks at evenly spaced seconds (frames at k+0, k+0.5 s, stream frame
    size dims(), stream timestamps), N in --nframes; one prefill, question at the end."""
import os, sys, json, time, math, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r101/ab'); ap.add_argument('--nframes', default='64:128:256:512:1024'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m100lib import *
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); NF = [int(x) for x in args.nframes.split(':')]; CH = 16; MARGIN = 5
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
pq = torch.tensor(proc.tokenizer.encode(pre_q, add_special_tokens=False), device=DEV); QMP = len(pq) - 1
@torch.no_grad()
def prefill(S):
    P = S['P']; cache = fwd(S, 0, P, None)
    for i0 in range(0, len(S['spans']), 48):
        ks = list(range(i0, min(i0 + 48, len(S['spans'])))); visb(S, ks); cache = fwd(S, S['spans'][ks[0]][0], S['spans'][ks[-1]][1], cache, ks)
        for k in ks: S['VC'].pop(k, None)
    return cache, maxpos(S, len(S['spans']) - 1)
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, lens=False, scorer=lscore)[0]]
def build_clip(vr, fps_v, n, t0, t1, fps, dur):
    ts = np.arange(t0 + 0.5 / fps, t1, 1.0 / fps); idx = [min(n - 1, int(round(t * fps_v))) for t in ts]
    arr = np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0)
    ab = [int(round(t * fps - 0.5)) for t in ts]; step = int(CH * fps); chunks = [list(range(c, min(c + step, len(arr)))) for c in range(0, len(arr), step)]
    chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': TXT0}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@'); tot = int(math.ceil(dur * fps)) + 1
    metas = [VideoMetadata(total_num_frames=tot, fps=fps, frames_indices=[ab[i] for i in c], duration=float(dur), video_backend='decord') for c in chunks]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[c]) for c in chunks], video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16); assert post == post_q
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=len(arr)))
def one(v):
    t0 = time.time(); x0 = next(x for x in QALL.values() if x['video_rel'] == v); qs = qof(v)[:args.smoke] if args.smoke else qof(v)
    vr1 = VideoReader(x0['video'], ctx=dcpu(0), width=320, height=240); vr2 = VideoReader(x0['video'], ctx=dcpu(0), width=448, height=336); fps_v = vr1.get_avg_fps(); n = len(vr1); dur = float(x0['duration'])
    LG = {i: {} for i in qs}; NT = {i: {} for i in qs}; tim = {}
    with torch.no_grad():
        c0 = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
        for i in qs: LG[i]['qonly_text'] = rd(c0, QMP, suffix(QALL[i], post_q))
        del c0; t1 = time.time()
        for i in qs:
            x = QALL[i]; ea, eb = min(x['ev_a'], x['ev_b']), max(x['ev_a'], x['ev_b']); a0, b0 = max(0.0, ea - MARGIN), min(dur, eb + MARGIN)
            if b0 - a0 < 4: b0 = min(dur, a0 + 4)
            for key, vr, fps, ok in (('ev1', vr1, 1.0, True), ('ev2', vr2, 2.0, eb - ea <= 120)):
                if not ok: continue
                S = build_clip(vr, fps_v, n, a0, b0, fps, dur); cache, mp = prefill(S); LG[i][key] = rd(cache, mp, suffix(x, post_q)); NT[i][key] = int(cache.layers[FULL[0]].keys.shape[2]); del S, cache
            torch.cuda.empty_cache()
        tim['evidence'] = round(time.time() - t1, 1)
        V = Vid(v); nC = V.nC
        for N in NF:
            t1 = time.time(); m = N // 2; ks = sorted({min(nC - 1, int((j + 0.5) * nC / m)) for j in range(m)})
            S = build(V.frames(ks), ks, nC); cache, mp = prefill(S); ntok = int(cache.layers[FULL[0]].keys.shape[2])
            for i in qs: LG[i][f'uni{N}'] = rd(cache, mp, suffix(QALL[i], post_q)); NT[i][f'uni{N}'] = ntok
            del S, cache; torch.cuda.empty_cache(); tim[f'uni{N}'] = round(time.time() - t1, 1)
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], ev=[QALL[i]['ev_a'], QALL[i]['ev_b']], lg=LG[i], ntok=NT[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, dur=dur, sec=tim, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows if k in r['lg']) for k in ['qonly_text', 'ev1', 'ev2'] + [f'uni{N}' for N in NF]}
    print(v, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'GB', vrow['gb_peak'], 'right', right, flush=True)
    torch.cuda.reset_peak_memory_stats()
print('model', os.environ.get('MEMC_MODEL'), 'part', args.part, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
if not args.smoke: open(f'{OD}/.part{args.part}', 'w').write('done')
print('ALL_DONE', flush=True)
