"""ovo-45 frame decode (CPU, streamttt env with working torchcodec): for every instance-level EC-Bench question, decode the 1-fps frames of
all lvu-07 C1std segments (union per video) with exactly the cache_frames.py pipeline (t+0.5 s, 448 wide, bilinear antialias), into
ovo_bench/results/r45/frames/<video>.npy + .json (duration, secs). Videos already in lvu_oracle_ecbench/data/frames1fps are skipped."""
import os, sys, json, math, hashlib, numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
EB = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench'; OD = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r45/frames'
os.makedirs(OD, exist_ok=True); SEG = 30; W = 448
Q = [json.loads(l) for l in open(f'{EB}/data/ec_count_q.jsonl')]
Q = [q for q in Q if str(q['answer']).strip().isdigit() and len(q['intervals']) == int(q['answer']) and all(b >= a for a, b in q['intervals'])]
def build_segments(q, dur):
    nseg = int(math.ceil(dur / SEG)); E = set()
    for a, b in q['intervals']:
        for k in range(int(a) // SEG, int(max(b - 1, a)) // SEG + 1):
            if k < nseg: E.add(k)
    E = sorted(E)
    cand = [k for k in range(nseg) if all(abs(k - e) >= 2 for e in E)]
    rng = np.random.default_rng(int(hashlib.md5(q['qid'].encode()).hexdigest()[:8], 16))
    D = sorted(rng.choice(cand, size=min(len(E), len(cand)), replace=False).tolist()) if cand else []
    return E, D, sorted(E + D)
def one(v):
    torch.set_num_threads(2)
    from torchcodec.decoders import VideoDecoder
    if os.path.exists(f'{EB}/data/frames1fps/{v}.npy') or os.path.exists(f'{OD}/{v}.npy'): return v, 'skip'
    d = VideoDecoder(f'{EB}/data/videos_raw/{v}.mp4'); m = d.metadata
    dur = float(m.duration_seconds if m.duration_seconds else m.end_stream_seconds)
    secs = sorted({t for q in Q if q['video'] == v for k in build_segments(q, dur)[2] for t in range(k * SEG, min((k + 1) * SEG, int(dur)))})
    h = int(round(m.height * W / m.width / 2) * 2); out = np.zeros((len(secs), h, W, 3), np.uint8)
    for i in range(0, len(secs), 240):
        ss = [min(t + 0.5, dur - 0.05) for t in secs[i:i + 240]]
        fr = d.get_frames_played_at(seconds=ss).data
        fr = F.interpolate(fr.float(), size=(h, W), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8)
        out[i:i + len(ss)] = fr.permute(0, 2, 3, 1).numpy()
    np.save(f'{OD}/{v}.tmp.npy', out); os.replace(f'{OD}/{v}.tmp.npy', f'{OD}/{v}.npy')
    json.dump(dict(duration=dur, secs=secs, h=h), open(f'{OD}/{v}.json', 'w')); return v, len(secs)
if __name__ == '__main__':
    vids = sorted({q['video'] for q in Q}); print('questions', len(Q), 'videos', len(vids), flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == 'check':   # pixel check against an existing lvu-07 cache
        v = '1FsiZgGZU70'; from torchcodec.decoders import VideoDecoder
        c = np.load(f'{EB}/data/frames1fps/{v}.npy', mmap_mode='r'); dur = json.load(open(f'{EB}/data/frames1fps/{v}.json'))['duration']
        d = VideoDecoder(f'{EB}/data/videos_raw/{v}.mp4'); m = d.metadata; h = int(round(m.height * W / m.width / 2) * 2); secs = list(range(600, 620))
        fr = d.get_frames_played_at(seconds=[min(t + 0.5, dur - 0.05) for t in secs]).data
        fr = F.interpolate(fr.float(), size=(h, W), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
        print('DECODE_CHECK exact fraction', float((fr == c[secs]).mean()), 'mean abs diff', float(np.abs(fr.astype(int) - c[secs].astype(int)).mean()), flush=True)
    with Pool(int(os.environ.get('NPROC', '8'))) as p:
        for v, n in p.imap_unordered(one, vids): print(v, n, flush=True)
    print('ALL_DONE', flush=True)
