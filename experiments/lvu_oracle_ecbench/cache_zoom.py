import os, json, numpy as np, torch, torch.nn.functional as F
from torchcodec.decoders import VideoDecoder
W, MAXF, PAD = 896, 32, 2.0
Q = json.load(open('data/lvb_howmany.json')); os.makedirs('data/zoom', exist_ok=True)
for q in Q:
    out = f"data/zoom/{q['uid']}.npy"
    if os.path.exists(out): continue
    d = VideoDecoder(f"data/videos_raw/{q['video']}.mp4"); m = d.metadata; dur = float(m.duration_seconds or m.end_stream_seconds)
    a, b = max(0.0, q['a'] - PAD), min(dur - 0.05, q['b'] + PAD)
    secs = list(np.arange(a + 0.25, b, 0.5))
    if len(secs) > MAXF: secs = list(np.linspace(a + 0.25, b - 0.25, MAXF))
    if len(secs) < 2: secs = [a, min(a + 0.5, dur - 0.05)]
    if len(secs) % 2: secs = secs[:-1]
    h = int(round(m.height * W / m.width / 2) * 2)
    fr = d.get_frames_played_at(seconds=[float(s) for s in secs]).data
    fr = F.interpolate(fr.float(), size=(h, W), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8)
    np.save(out, fr.permute(0, 2, 3, 1).numpy()); json.dump(dict(secs=[float(s) for s in secs], duration=dur), open(f"data/zoom/{q['uid']}.json", 'w'))
print('cached', len(Q))
