"""ovo-111 data (CPU): videos for the evidence-time questions (data/vmt/qa_time.json).
--src an: HF dataset friedrichor/ActivityNet_Captions, the 8 parts ActivityNet_Videos.tar.part-00x (~42 GB) -> data/vmt/raw_an/parts; one streaming
pass over the concatenated parts extracts only the videos VideoMarathon uses (basename stem == v_<YouTube id>), then the parts are deleted (lead,
2026-11-13: keep only the used videos). --src yc: HF dataset nguyenminh04/youcook2-videos, videos/<id>.mp4, downloaded one by one for the needed ids.
Every raw video is transcoded exactly as data/vript/v2 (vript/vript_transcode.py: 2 fps, short side 448 never upscaled, even long side, H.264
veryfast CRF 20, keyframe every 10 frames, no audio) -> data/vmt/v2/<stem>.mp4, then the raw file is deleted. Writes data/vmt/v2_<src>.json."""
import os, sys, json, time, subprocess, argparse, tarfile, shutil
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument('--src', required=True); ap.add_argument('--workers', type=int, default=12); ap.add_argument('--threads', type=int, default=2)
args = ap.parse_args()
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/vmt'; os.makedirs(f'{D}/v2', exist_ok=True)
FF = '/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2'
Q = json.load(open(f'{D}/qa_time.json')); SRC = {'an': 'ActivityNet', 'yc': 'YouCook2'}[args.src]
need = sorted({os.path.basename(x['video'])[:-4] for x in Q if x['source'] == SRC}); print(SRC, 'needed videos', len(need), flush=True)
RAW = f'{D}/raw_{args.src}'; os.makedirs(RAW, exist_ok=True)
from huggingface_hub import hf_hub_download, HfApi
def transcode(src):
    stem = os.path.splitext(os.path.basename(src))[0]; dst = f'{D}/v2/{stem}.mp4'
    if os.path.exists(dst): os.remove(src); return 1
    tmp = dst + f'.tmp{os.getpid()}.mp4'; t = time.time()
    r = subprocess.run([FF, '-y', '-loglevel', 'error', '-threads', str(args.threads), '-i', src, '-vf', "fps=2,scale=w='if(lte(iw,ih),min(iw,448),-2)':h='if(lte(iw,ih),-2,min(ih,448))'", '-c:v', 'libx264', '-preset', 'veryfast',
                        '-crf', '20', '-g', '10', '-an', tmp], capture_output=True, text=True)
    if r.returncode != 0:
        print('FAIL', stem, r.stderr[-200:], flush=True)
        if os.path.exists(tmp): os.remove(tmp)
        return 0
    os.replace(tmp, dst); os.remove(src); return 1
EX = ThreadPoolExecutor(args.workers); futs = []; t0 = time.time()
if args.src == 'an':
    PD = f'{RAW}/parts'; parts = [f'ActivityNet_Videos.tar.part-00{i}' for i in range(8)]
    for p in parts:
        if not os.path.exists(f'{PD}/{p}'): hf_hub_download('friedrichor/ActivityNet_Captions', p, repo_type='dataset', local_dir=PD)
        print('downloaded', p, round(os.path.getsize(f'{PD}/{p}') / 1e9, 2), 'GB', round(time.time() - t0), 's', flush=True)
    class Chain:
        def __init__(s, fs): s.fs = fs; s.i = 0; s.f = open(fs[0], 'rb')
        def read(s, n=-1):
            out = b''
            while n < 0 or len(out) < n:
                b = s.f.read(-1 if n < 0 else n - len(out))
                if b: out += b; continue
                s.f.close(); s.i += 1
                if s.i >= len(s.fs): break
                s.f = open(s.fs[s.i], 'rb')
            return out
    want = set(need); got = set(); names = 0
    with tarfile.open(fileobj=Chain([f'{PD}/{p}' for p in parts]), mode='r|') as tf:
        for m in tf:
            if not m.isfile(): continue
            names += 1; stem = os.path.splitext(os.path.basename(m.name))[0]
            if stem in want and stem not in got:
                f = tf.extractfile(m); dst = f'{RAW}/{stem}{os.path.splitext(m.name)[1]}'
                with open(dst, 'wb') as fo: shutil.copyfileobj(f, fo)
                got.add(stem); futs.append(EX.submit(transcode, dst))
    print('tar members', names, 'extracted', len(got), 'of', len(want), round(time.time() - t0), 's', flush=True)
    missing = sorted(want - got)
else:
    have = {f.split('/')[-1][:-4] for f in HfApi().list_repo_files('nguyenminh04/youcook2-videos', repo_type='dataset') if f.startswith('videos/') and f.endswith('.mp4')}
    todo = [v for v in need if v in have and not os.path.exists(f'{D}/v2/{v}.mp4')]; missing = sorted(set(need) - have)
    def dl(v):
        p = hf_hub_download('nguyenminh04/youcook2-videos', f'videos/{v}.mp4', repo_type='dataset', local_dir=RAW); return transcode(p)
    futs = [EX.submit(dl, v) for v in todo]
ok = sum(f.result() for f in futs); EX.shutdown()
done = sorted(os.path.splitext(f)[0] for f in os.listdir(f'{D}/v2') if f.endswith('.mp4') and '.tmp' not in f)
json.dump(dict(source=SRC, needed=len(need), transcoded_now=ok, missing_in_source=missing, have=[v for v in need if v in set(done)]), open(f'{D}/v2_{args.src}.json', 'w'))
if args.src == 'an':
    shutil.rmtree(f'{RAW}/parts', ignore_errors=True); print('parts deleted', flush=True)
print('FETCH_DONE', SRC, 'needed', len(need), 'transcoded now', ok, 'missing in source', len(missing), 'seconds', round(time.time() - t0), flush=True)
