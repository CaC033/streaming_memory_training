"""t002 step 0b (CPU) = ovo-104 vript_transcode.py with paths from the environment: transcode each raw Vript video to 2 fps, short side 448
(never upscaled; aspect kept, even long side) so that both later resizes (Qwen stream dims() <= 448 px long side; WeMM smart_resize max
256*32*32 px) start from a frame at least as large as their target, H.264 CRF 20, preset veryfast, keyframe every 10 frames (5 s), no audio
-> $T002_DATA/videos/v2/<vid>.mp4. Frame 2k = time k s, frame 2k+1 = k + 0.5 s (ffmpeg fps filter).
ffmpeg: $FFMPEG, else the binary shipped with the imageio-ffmpeg pip package (ovo-104 used imageio-ffmpeg 0.5.1 = ffmpeg-linux64-v4.2.2;
a different ffmpeg / x264 build can change pixel values slightly). Waits for raw files still downloading (fetch_videos.py running in parallel).
--workers parallel ffmpeg processes, --threads per process (ovo-104: 8 x 4)."""
import os, sys, json, time, subprocess, argparse
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--list', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'videos_needed.json')); ap.add_argument('--vids', default=''); ap.add_argument('--out', default=''); ap.add_argument('--nowait', action='store_true')
args = ap.parse_args()
D = os.environ['T002_DATA']; RAW = f'{D}/raw'; OUT = args.out or f'{D}/videos/v2'; os.makedirs(OUT, exist_ok=True)
FF = os.environ.get('FFMPEG') or __import__('imageio_ffmpeg').get_ffmpeg_exe()
sel = json.load(open(args.list))['videos']
if args.vids: sel = [x for x in sel if x['vid'] in set(args.vids.split(','))]
if args.limit: sel = sel[:args.limit]
def one(x):
    src, dst = f"{RAW}/{x['vid']}.mp4", f"{OUT}/{x['vid']}.mp4"
    if os.path.exists(dst): return 0
    while not (os.path.exists(src) and os.path.getsize(src) == x['bytes']):
        if args.nowait: print('MISSING', x['vid'], flush=True); return 0
        time.sleep(30)
    try: fd = os.open(dst + '.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError: return 0
    t = time.time(); tmp = dst + f'.tmp{os.getpid()}.mp4'
    r = subprocess.run([FF, '-y', '-loglevel', 'error', '-threads', str(args.threads), '-i', src, '-vf', "fps=2,scale=w='if(lte(iw,ih),min(iw,448),-2)':h='if(lte(iw,ih),-2,min(ih,448))'", '-c:v', 'libx264', '-preset', 'veryfast',
                        '-crf', '20', '-g', '10', '-an', tmp], capture_output=True, text=True)
    if r.returncode != 0: os.remove(dst + '.lock'); print('FAIL', x['vid'], r.stderr[-300:], flush=True); return 0
    os.replace(tmp, dst); os.remove(dst + '.lock'); print('done', x['vid'], round(x['duration'] / 60, 1), 'min in', round(time.time() - t, 1), 's', flush=True); return 1
print('ffmpeg', FF, 'videos', len(sel), flush=True)
with ThreadPoolExecutor(args.workers) as ex: n = sum(ex.map(one, sel))
print('TRANSCODE_DONE', n, flush=True)
