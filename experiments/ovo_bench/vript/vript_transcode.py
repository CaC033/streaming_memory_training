"""ovo-104 data step 3 (CPU): transcode each selected raw Vript video to 2 fps, short side 448 (never upscaled; aspect kept, even long side) so that both later
resizes (Qwen stream dims() <= 448 px long side; WeMM smart_resize max 256*32*32 px) start from a frame at least as large as their target,
giving the same sizes as from the original video, H.264 CRF 20,
keyframe every 10 frames (5 s), no audio -> data/vript/v2/<vid>.mp4. Frame 2k = time k s, frame 2k+1 = k + 0.5 s (ffmpeg fps filter).
Waits for raw files still downloading. --workers parallel ffmpeg processes, --threads per process."""
import os, sys, json, time, subprocess, argparse
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args()
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/vript'; os.makedirs(f'{D}/v2', exist_ok=True)
FF = '/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2'
sel = json.load(open(f'{D}/sel600.json'))
if args.limit: sel = sel[:args.limit]
def one(x):
    src, dst = f"{D}/raw/{x['vid']}.mp4", f"{D}/v2/{x['vid']}.mp4"
    if os.path.exists(dst): return 0
    while not os.path.exists(src): time.sleep(30)
    try: fd = os.open(dst + '.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError: return 0
    t = time.time(); tmp = dst + f'.tmp{os.getpid()}.mp4'
    r = subprocess.run([FF, '-y', '-loglevel', 'error', '-threads', str(args.threads), '-i', src, '-vf', "fps=2,scale=w='if(lte(iw,ih),min(iw,448),-2)':h='if(lte(iw,ih),-2,min(ih,448))'", '-c:v', 'libx264', '-preset', 'veryfast',
                        '-crf', '20', '-g', '10', '-an', tmp], capture_output=True, text=True)
    if r.returncode != 0: os.remove(dst + '.lock'); print('FAIL', x['vid'], r.stderr[-300:], flush=True); return 0
    os.replace(tmp, dst); os.remove(dst + '.lock'); print('done', x['vid'], round(x['duration'] / 60, 1), 'min in', round(time.time() - t, 1), 's', flush=True); return 1
with ThreadPoolExecutor(args.workers) as ex: n = sum(ex.map(one, sel))
print('TRANSCODE_DONE', n, flush=True)
