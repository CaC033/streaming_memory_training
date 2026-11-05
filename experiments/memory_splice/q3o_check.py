
"""q3o_check.py: (1) streaming chunk-by-chunk full KV vs (2) one forward over the same tokens vs (3) the official HF thinker forward on the
complete prompt (same single 2-fps video); answer logits for 3 LVBench questions on the first N seconds of one video."""
import sys, json, math, time, numpy as np, torch
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memq3o import *
from decord import VideoReader, cpu as dcpu
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
B0 = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
Q = [json.loads(l) for l in open(f'{B0}/data/lvb_full_stream.jsonl')]; v = Q[0]['video_rel']; qs = [x for x in Q if x['video_rel'] == v][:3]
path = f'/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/videos_raw/{v}.mp4'
vr0 = VideoReader(path, ctx=dcpu(0)); h0, w0 = vr0[0].shape[:2]; del vr0
def dims(w, h, lo=98, hi=112):
    best = None
    for hh in range(1, 64):
        for ww in range(1, 64):
            if lo <= hh * ww <= hi:
                key = (abs(math.log((ww / hh) / (w / h))), -hh * ww)
                if best is None or key < best[0]: best = (key, hh, ww)
    return best[2] * 32, best[1] * 32
W_, H_ = dims(w0, h0); vr = VideoReader(path, ctx=dcpu(0), width=W_, height=H_); fps = vr.get_avg_fps(); n = len(vr)
arr = vr.get_batch([min(n - 1, int(round(t * fps))) for k in range(N) for t in (k, k + 0.5)]).asnumpy()
Bc = build_cpu_q3o(arr, N, 'The following is a video stream, shown in time order.')
print('pre', repr(Bc['pre'][:120]), 'grid', Bc['inp']['video_grid_thw'].tolist(), 'spg', Bc['inp']['video_second_per_grid'])
S = build_gpu(Bc)
print('P', S['P'], 'spans', S['spans'][:2], S['spans'][-1], 'tok/chunk', [b - a for a, b in S['spans'][:3]], 'maxpos', maxpos(S, N - 1), 'pos t of chunk 0..2', [int(S['pos'][0, 0, a + 1]) for a, b in S['spans'][:3]])
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
def ask_all(cache):
    out = []
    for x in qs:
        st = {li: (cache.layers[li].keys, cache.layers[li].values) for li in FULL}
        lg, _ = answer(S, cache, maxpos(S, N - 1), qtext(x)); out.append(lg[:len(x['options'])].cpu())
        for li, (k_, v_) in st.items(): cache.layers[li].keys = k_; cache.layers[li].values = v_
    return out
torch.cuda.synchronize(); t0 = time.time()
cache = fwd(S, 0, S['P'], None)
for k in range(N):
    a, b = S['spans'][k]; cache = fwd(S, a, b, cache, [k])
torch.cuda.synchronize(); ts = time.time() - t0
print('stream: %.1f s for %d chunks (%.3f s/chunk), cache len %d, peak mem %.1f GB' % (ts, N, ts / N, cache.layers[0].keys.shape[2], torch.cuda.max_memory_allocated() / 1e9))
r1 = ask_all(cache); del cache; S['VC'] = {}
c2 = fwd(S, 0, S['spans'][-1][1], None, list(range(N))); r2 = ask_all(c2); del c2
for i, x in enumerate(qs):
    full = Bc['pre'] + '\n' + qtext(x) + "\nAnswer with the option's letter from the given choices directly." + Bc['post']
    fi = dict(proc(text=[full], **Bc['kw'])); fi = {k_: (v_.to(DEV) if hasattr(v_, 'to') else v_) for k_, v_ in fi.items()}; fi['pixel_values_videos'] = fi['pixel_values_videos'].to(torch.bfloat16)
    with torch.no_grad(): out = model(**fi)
    g = out.logits[0, -1].float(); r3 = torch.stack([torch.logsumexp(g[LET[L]], 0) for L in LETTERS])[:len(x['options'])].cpu()
    print('q%d stream %s | one-forward %s | official %s | max diff stream-one %.3f stream-official %.3f | pred %d %d %d gt %d' % (i, [round(float(t), 2) for t in r1[i]], [round(float(t), 2) for t in r2[i]], [round(float(t), 2) for t in r3],
          float((r1[i] - r2[i]).abs().max()), float((r1[i] - r3).abs().max()), int(r1[i].argmax()), int(r2[i].argmax()), int(r3.argmax()), x['gt']))
print('CHECK_DONE')

