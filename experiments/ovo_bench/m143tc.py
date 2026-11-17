"""ovo-143 transcode (CPU): data/panda300/<yid>.mp4 (yt-dlp, video only, <=480p) -> data/panda300/v2/<yid>.mp4 with the exact ffmpeg settings of
vmt/vmt_fetch.py transcode() (2 fps, short side <= 448, libx264 veryfast crf 20 g 10, no audio). Only videos marked 'ok' in done.log. Originals are kept.
Skips existing outputs; writes data/panda300/v2/transcode.log (one json line per video)."""
import os, sys, json, time, subprocess
from concurrent.futures import ThreadPoolExecutor
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/panda300'; O = f'{D}/v2'; os.makedirs(O, exist_ok=True)
FF = '/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2'
TH = int(os.environ.get('TC_THREADS', '4')); WK = int(os.environ.get('TC_WORKERS', '8'))
ok = [l.split()[0] for l in open(f'{D}/done.log') if len(l.split()) == 2 and l.split()[1] == 'ok']
todo = sorted([y for y in ok if not os.path.exists(f'{O}/{y}.mp4') and os.path.exists(f'{D}/{y}.mp4')], key=lambda y: -os.path.getsize(f'{D}/{y}.mp4'))
todo = todo[::-1] if os.environ.get('TC_REV') == '1' else todo
print('ok', len(ok), 'todo', len(todo), flush=True)
def one(y):
    src = f'{D}/{y}.mp4'; dst = f'{O}/{y}.mp4'; tmp = dst + f'.tmp{os.getpid()}.mp4'; t = time.time()
    r = subprocess.run([FF, '-y', '-loglevel', 'error', '-threads', str(TH), '-i', src, '-vf', "fps=2,scale=w='if(lte(iw,ih),min(iw,448),-2)':h='if(lte(iw,ih),-2,min(ih,448))'", '-c:v', 'libx264', '-preset', 'veryfast',
                        '-crf', '20', '-g', '10', '-an', tmp], capture_output=True, text=True)
    if r.returncode != 0:
        if os.path.exists(tmp): os.remove(tmp)
        rec = dict(yid=y, ok=0, err=r.stderr[-300:], sec=round(time.time() - t, 1))
    else: os.replace(tmp, dst); rec = dict(yid=y, ok=1, sec=round(time.time() - t, 1))
    open(f'{O}/transcode.log', 'a').write(json.dumps(rec) + '\n'); print(json.dumps(rec), flush=True); return rec
with ThreadPoolExecutor(WK) as ex: res = list(ex.map(one, todo))
print('TC_DONE ok', sum(r['ok'] for r in res), 'fail', sum(1 - r['ok'] for r in res), flush=True)
