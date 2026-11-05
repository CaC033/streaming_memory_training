import os, sys, json, math, time
import numpy as np
from multiprocessing import Pool
from PIL import Image
X = os.environ['X']; OUT = f'{X}/data/lvb_frame_cache'; os.makedirs(OUT, exist_ok=True)
MAXPX = 262144
def fit(img):
    w, h = img.size
    s = min(1.0, math.sqrt(MAXPX / (w * h))); nw, nh = max(32, int(w * s) // 32 * 32), max(32, int(h * s) // 32 * 32)
    return np.asarray(img.convert('RGB').resize((nw, nh), Image.BICUBIC)) if (nw, nh) != (w, h) else np.asarray(img.convert('RGB'))
def work(path):
    from malow.video.sampling import load_base_last_2seconds_c2l_video_frames_with_timestamps as L
    vid = os.path.basename(os.path.realpath(path))[:-4]; dst = f'{OUT}/{vid}.npz'
    if os.path.exists(dst): return vid, 0
    t = time.time(); e, b, et, bt, term = L(path, 766, 2, tail_seconds=2.0)
    np.savez(dst + '.tmp.npz', enc=np.stack([fit(x) for x in e]), base=np.stack([fit(x) for x in b]), enc_times=np.array(et), base_times=np.array(bt), term=np.array(term))
    os.replace(dst + '.tmp.npz', dst); return vid, round(time.time() - t)
if __name__ == '__main__':
    real = sorted({os.path.realpath(f'{X}/data/lvb_videos/{f}') for f in os.listdir(f'{X}/data/lvb_videos')})
    print('videos', len(real), flush=True)
    with Pool(int(os.environ.get('NPROC', 16))) as p:
        for i, (v, s) in enumerate(p.imap_unordered(work, real)): print(i + 1, v, s, 's', flush=True)
    print('CACHE_DONE', flush=True)

