"""ovo-147 transcode (CPU): YouTube downloads data/vmt/yt147/raw/<stem>.* (yt-dlp, video only, <=480p; the ActivityNet / YouCook2 videos of
data/vmt/qa_time.json that the HF sources lacked, v2_{an,yc}.json missing_in_source) -> data/vmt/v2/<stem>.mp4 with the exact ffmpeg command of
vmt/vmt_fetch.py (2 fps, short side 448 never upscaled, H.264 veryfast CRF 20, keyframe every 10 frames, no audio); raw deleted after success.
Writes data/vmt/yt147/tc.json."""
import os, json, time, subprocess, glob
from concurrent.futures import ThreadPoolExecutor
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/vmt'
FF = '/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2'
def transcode(src):
    stem = os.path.basename(src).split('.')[0]; dst = f'{D}/v2/{stem}.mp4'
    if os.path.exists(dst): return stem, 'exists'
    tmp = dst + f'.tmp{os.getpid()}.mp4'
    r = subprocess.run([FF, '-y', '-loglevel', 'error', '-threads', '2', '-i', src, '-vf', "fps=2,scale=w='if(lte(iw,ih),min(iw,448),-2)':h='if(lte(iw,ih),-2,min(ih,448))'", '-c:v', 'libx264', '-preset', 'veryfast',
                        '-crf', '20', '-g', '10', '-an', tmp], capture_output=True, text=True)
    if r.returncode != 0:
        if os.path.exists(tmp): os.remove(tmp)
        return stem, 'FAIL ' + r.stderr[-200:]
    os.replace(tmp, dst); os.remove(src); return stem, 'ok'
import re
srcs = sorted(f for f in glob.glob(f'{D}/yt147/raw/*') if re.fullmatch(r'[^.]+\.(mp4|webm|mkv)', os.path.basename(f)))
t0 = time.time(); res = dict(ThreadPoolExecutor(14).map(transcode, srcs))
json.dump(res, open(f'{D}/yt147/tc.json', 'w'), indent=0)
print('TC_DONE', len(srcs), {k: sum(v.startswith(k) for v in res.values()) for k in ('ok', 'exists', 'FAIL')}, round(time.time() - t0), 's', flush=True)
