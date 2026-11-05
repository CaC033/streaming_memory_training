import os, sys, json, time, numpy as np, torch, torch.nn.functional as F
from torchcodec.decoders import VideoDecoder
W = 448
if len(sys.argv) > 1:
    vids = json.load(open(sys.argv[1]))
else:
    qids = set(json.load(open('data/pilot22_qids.json')))
    vids = sorted({json.loads(l)['video'] for l in open('data/ec_count_q.jsonl') if json.loads(l)['qid'] in qids})
os.makedirs('data/frames1fps', exist_ok=True)
for v in vids:
    out = f'data/frames1fps/{v}.npy'
    if os.path.exists(out): print('skip', v, flush=True); continue
    t0 = time.time(); d = VideoDecoder(f'data/videos_raw/{v}.mp4'); m = d.metadata
    dur = float(m.duration_seconds if m.duration_seconds else m.end_stream_seconds)
    secs = [t + 0.5 for t in range(int(dur))]
    H0, W0 = m.height, m.width; h = int(round(H0 * W / W0 / 2) * 2)
    mm = np.lib.format.open_memmap(out + '.tmp.npy', mode='w+', dtype=np.uint8, shape=(len(secs), h, W, 3))
    for i in range(0, len(secs), 240):
        ss = [min(s, dur - 0.05) for s in secs[i:i+240]]
        fr = d.get_frames_played_at(seconds=ss).data
        fr = F.interpolate(fr.float(), size=(h, W), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8)
        mm[i:i+len(ss)] = fr.permute(0, 2, 3, 1).numpy()
    mm.flush(); del mm; os.replace(out + '.tmp.npy', out)
    json.dump(dict(duration=dur, n=len(secs), h=h), open(f'data/frames1fps/{v}.json', 'w'))
    print('cached', v, len(secs), h, '%.0fs' % (time.time() - t0), flush=True)
print('CACHE_DONE', flush=True)

