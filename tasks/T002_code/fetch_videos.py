"""t002 step 0a (CPU, network): fetch the Vript source videos listed in videos_needed.json from the Hugging Face dataset Mutonix/Vript
(= ovo-104 vript_fetch.py + vript_zip.py): every video is ONE member of vript_long_videos/video_<zip>_of_1095.zip; the member is read with
HTTP Range requests (the zip is never downloaded as a whole). Output: $T002_DATA/raw/<vid>.mp4 (size checked against the listed bytes).
--part/--nparts split by zip (one zip opened once per worker); --dry_run prints the plan (zips, videos, GB) and checks that the first zip is
reachable (HEAD request + zip directory read) without downloading any video. Existing complete files are skipped, so the script can be rerun.
If Hugging Face asks for authentication (gated dataset or rate limits), accept the terms on the dataset page and export HF_TOKEN=<token>; it is sent as a Bearer header. ovo-104 fetched without a token.
The video cut_meta files are NOT needed (streams.json already holds the segment texts)."""
import io, os, sys, json, time, zipfile, argparse, collections, shutil, requests
BASE = 'https://huggingface.co/datasets/Mutonix/Vript/resolve/main/'
HDR = {'Authorization': f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get('HF_TOKEN') else {}
class RangeFile(io.RawIOBase):
    def __init__(s, path, block=8 << 20):
        s.sess = requests.Session(); s.sess.headers.update(HDR); r = s.sess.head(BASE + path, allow_redirects=True, timeout=60); r.raise_for_status()
        s.url = r.url; s.size = int(r.headers['Content-Length']); s.pos = 0; s.block = block; s.buf = b''; s.b0 = -1
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, off, whence=0):
        s.pos = off if whence == 0 else (s.pos + off if whence == 1 else s.size + off); return s.pos
    def _get(s, a, b):
        for k in range(6):
            try:
                r = s.sess.get(s.url, headers={'Range': f'bytes={a}-{b - 1}'}, timeout=120); r.raise_for_status(); return r.content
            except Exception as e:
                if k == 5: raise
                time.sleep(5 * (k + 1))
    def read(s, n=-1):
        if n < 0: n = s.size - s.pos
        n = min(n, s.size - s.pos)
        if n <= 0: return b''
        if not (s.b0 <= s.pos and s.pos + n <= s.b0 + len(s.buf)):
            a = s.pos; b = min(s.size, a + max(n, s.block)); s.buf = s._get(a, b); s.b0 = a
        o = s.pos - s.b0; out = s.buf[o:o + n]; s.pos += len(out); return out
    def readinto(s, b):
        d = s.read(len(b)); b[:len(d)] = d; return len(d)
def open_zip(path): return zipfile.ZipFile(RangeFile(path))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--list', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'videos_needed.json')); ap.add_argument('--vids', default=''); ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()
    D = os.environ['T002_DATA']; RAW = f'{D}/raw'; os.makedirs(RAW, exist_ok=True)
    sel = json.load(open(args.list))['videos']
    if args.vids: sel = [x for x in sel if x['vid'] in set(args.vids.split(','))]
    byz = collections.defaultdict(list)
    for x in sel: byz[x['zip']].append(x)
    zs = sorted(byz)[args.part::args.nparts]
    if args.limit: zs = zs[:args.limit]
    todo_all = [x for z in zs for x in byz[z] if not (os.path.exists(f"{RAW}/{x['vid']}.mp4") and os.path.getsize(f"{RAW}/{x['vid']}.mp4") == x['bytes'])]
    print('plan: zips', len(zs), 'videos', sum(len(byz[z]) for z in zs), 'to fetch', len(todo_all), 'GB', round(sum(x['bytes'] for x in todo_all) / 1e9, 2), flush=True)
    if args.dry_run:
        z = zs[0]; zf = open_zip(f'vript_long_videos/video_{z}_of_1095.zip'); names = {n.rsplit('/', 1)[-1]: n for n in zf.namelist()}
        for x in byz[z]:
            zi = zf.getinfo(names[x['member']]); print('DRY zip', z, 'member', x['member'], 'listed bytes', x['bytes'], 'zip says', zi.file_size, 'compress_type', zi.compress_type, 'ok', zi.file_size == x['bytes'], flush=True)
        print('DRY_RUN_DONE', flush=True); sys.exit(0)
    t0 = time.time(); nb = 0; done = 0
    for z in zs:
        todo = [x for x in byz[z] if not os.path.exists(f"{RAW}/{x['vid']}.mp4")]
        if not todo: continue
        for k in range(5):
            try:
                zf = open_zip(f'vript_long_videos/video_{z}_of_1095.zip'); names = {n.rsplit('/', 1)[-1]: n for n in zf.namelist()}
                for x in todo:
                    tmp = f"{RAW}/{x['vid']}.mp4.part"
                    with zf.open(names[x['member']]) as src, open(tmp, 'wb') as dst: shutil.copyfileobj(src, dst, 64 << 20)
                    assert os.path.getsize(tmp) == x['bytes'], (x['vid'], os.path.getsize(tmp), x['bytes'])
                    os.replace(tmp, f"{RAW}/{x['vid']}.mp4"); nb += x['bytes']; done += 1
                break
            except Exception as e:
                print('retry', z, repr(e)[:200], flush=True); time.sleep(30 * (k + 1))
                todo = [x for x in byz[z] if not os.path.exists(f"{RAW}/{x['vid']}.mp4")]
        print('zip', z, 'videos done', done, 'GB', round(nb / 1e9, 1), 'MB/s', round(nb / 1e6 / (time.time() - t0), 1), flush=True)
    print('FETCH_DONE', flush=True)
