import os, sys, json, numpy as np, torch, torch.nn.functional as F
from torchcodec.decoders import VideoDecoder
N, W = 768, 448
vids = json.load(open(sys.argv[1])); os.makedirs('data/frames768', exist_ok=True)
for v in vids:
    out = f'data/frames768/{v}.npy'
    if os.path.exists(out): continue
    d = VideoDecoder(f'data/videos_raw/{v}.mp4'); m = d.metadata; dur = float(m.duration_seconds or m.end_stream_seconds)
    secs = [min((i + 0.5) * dur / N, dur - 0.05) for i in range(N)]
    h = int(round(m.height * W / m.width / 2) * 2); arr = np.zeros((N, h, W, 3), np.uint8)
    for i in range(0, N, 128):
        fr = d.get_frames_played_at(seconds=secs[i:i + 128]).data
        fr = F.interpolate(fr.float(), size=(h, W), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8)
        arr[i:i + len(fr)] = fr.permute(0, 2, 3, 1).numpy()
    np.save(out + '.tmp.npy', arr); os.replace(out + '.tmp.npy', out); json.dump(dict(duration=dur, secs=secs), open(f'data/frames768/{v}.json', 'w'))
    print('cached', v, flush=True)
