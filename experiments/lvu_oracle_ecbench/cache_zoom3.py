import os, json, numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
W, NMAX, PAD = 448, 3072, 2.0
def work(q):
    torch.set_num_threads(1)
    from torchcodec.decoders import VideoDecoder
    out = f"data/zoom3/{q['uid']}.npy"
    if os.path.exists(out.replace('.npy', '.json')): return q['uid']
    d = VideoDecoder(f"data/videos_raw/{q['video']}.mp4"); m = d.metadata; dur = float(m.duration_seconds or m.end_stream_seconds)
    a, b = max(0.0, q['a'] - PAD), min(dur - 0.05, q['b'] + PAD); h = int(round(m.height * W / m.width / 2) * 2)
    n = min(NMAX, int((b - a) * 2)); n -= n % 6
    secs = list(np.linspace(a + 0.25, b - 0.25, n))
    arr = np.zeros((len(secs), h, W, 3), np.uint8)
    for i in range(0, len(secs), 128):
        fr = d.get_frames_played_at(seconds=[float(s) for s in secs[i:i + 128]]).data
        fr = F.interpolate(fr.float(), size=(h, W), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8)
        arr[i:i + len(fr)] = fr.permute(0, 2, 3, 1).numpy()
    np.save(out + '.tmp.npy', arr); os.replace(out + '.tmp.npy', out)
    json.dump(dict(secs=[float(s) for s in secs], duration=dur), open(out.replace('.npy', '.json'), 'w'))
    return q['uid']
if __name__ == '__main__':
    Q = [q for q in json.load(open('data/lvb_howmany.json')) if q['b'] - q['a'] > 600]; os.makedirs('data/zoom3', exist_ok=True)
    with Pool(8) as p:
        for i, u in enumerate(p.imap_unordered(work, Q)): print('cached', i + 1, u, flush=True)

