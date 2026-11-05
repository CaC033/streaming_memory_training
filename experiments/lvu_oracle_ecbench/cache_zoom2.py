import os, json, numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
W, CAP, PAD = 448, 512, 2.0
def work(q):
    torch.set_num_threads(1)
    from torchcodec.decoders import VideoDecoder
    d = VideoDecoder(f"data/videos_raw/{q['video']}.mp4"); m = d.metadata; dur = float(m.duration_seconds or m.end_stream_seconds)
    a, b = max(0.0, q['a'] - PAD), min(dur - 0.05, q['b'] + PAD); h = int(round(m.height * W / m.width / 2) * 2)
    for name, step in [('1fps', 1.0), ('2fps', 0.5)]:
        out = f"data/zoom2/{q['uid']}_{name}.npy"
        if os.path.exists(out.replace('.npy', '.json')): continue
        secs = list(np.arange(a + step / 2, b, step))
        if len(secs) > CAP: secs = list(np.linspace(a + step / 2, b - step / 2, CAP))
        if len(secs) % 2: secs = secs[:-1]
        arr = np.zeros((len(secs), h, W, 3), np.uint8)
        for i in range(0, len(secs), 128):
            fr = d.get_frames_played_at(seconds=[float(s) for s in secs[i:i + 128]]).data
            fr = F.interpolate(fr.float(), size=(h, W), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8)
            arr[i:i + len(fr)] = fr.permute(0, 2, 3, 1).numpy()
        np.save(out + '.tmp.npy', arr); os.replace(out + '.tmp.npy', out)
        json.dump(dict(secs=[float(s) for s in secs], duration=dur), open(out.replace('.npy', '.json'), 'w'))
    return q['uid']
if __name__ == '__main__':
    Q = [q for q in json.load(open('data/lvb_howmany.json')) if q['b'] - q['a'] > 30]; os.makedirs('data/zoom2', exist_ok=True)
    with Pool(8) as p:
        for i, u in enumerate(p.imap_unordered(work, Q)): print('cached', i + 1, u, flush=True)
