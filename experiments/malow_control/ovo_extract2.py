import requests, os, time, json, threading
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
X = os.environ['X']
URL = 'https://huggingface.co/datasets/zhuomingliu/MaLoW_others/resolve/6ed5b7129b966c22535a988d7ba20cc320f7abea/ovobench-2fps-min64.tar'
bw = pd.read_parquet(f'{X}/data/ovo-annotations/backward/test-00000-of-00001.parquet')
want = set(f"{i}.mp4" for i in bw['id']); outdir = f'{X}/data/ovo_chunked_2fps'
for f in os.listdir(outdir):
    if f.endswith('.part'): os.remove(os.path.join(outdir, f))
loc = threading.local(); cache = {'u': None, 't': 0}; lock = threading.Lock()
def sess():
    if not hasattr(loc, 's'): loc.s = requests.Session()
    return loc.s
def url():
    with lock:
        if cache['u'] is None or time.time() - cache['t'] > 1500:
            cache['u'] = requests.head(URL, allow_redirects=True, timeout=60).url; cache['t'] = time.time()
        return cache['u']
def get(off, n):
    out = bytearray()
    while n > 0:
        take = min(n, 32 << 20)
        for a in range(10):
            try:
                d = sess().get(url(), headers={'Range': f'bytes={off}-{off+take-1}'}, timeout=180).content
                if len(d) == take: break
                with lock: cache['u'] = None
            except Exception as e:
                print('retry', a, e, flush=True); time.sleep(3)
                with lock: cache['u'] = None
        assert len(d) == take; out += d; off += take; n -= take
    return bytes(out)
IDX = f'{X}/data/tar_index.json'
if os.path.exists(IDX): index = json.load(open(IDX))
else:
    index = {}; off = 0; k = 0; t0 = time.time()
    while True:
        h = get(off, 512)
        if h == b'\0' * 512: break
        name = h[0:100].rstrip(b'\0').decode(); size = int(h[124:136].rstrip(b'\0 ').decode() or '0', 8)
        if h[156:157] == b'L':
            name = get(off + 512, size).rstrip(b'\0').decode(); off += 512 + ((size + 511) // 512) * 512
            h = get(off, 512); size = int(h[124:136].rstrip(b'\0 ').decode() or '0', 8)
        if '/chunked_videos/' in name: index[os.path.basename(name)] = [off + 512, size]
        off += 512 + ((size + 511) // 512) * 512; k += 1
        if k % 500 == 0: print('indexed', k, round(off / 1e9, 1), 'GB', round(time.time() - t0), 's', flush=True)
    json.dump(index, open(IDX, 'w')); print('index done', len(index), flush=True)
todo = [w for w in sorted(want) if not os.path.exists(os.path.join(outdir, w))]
missing = [w for w in todo if w not in index]
print('todo', len(todo), 'not in tar', len(missing), missing[:10], flush=True)
def job(w):
    o, s = index[w]; dst = os.path.join(outdir, w)
    with open(dst + '.part', 'wb') as f:
        p = 0
        while p < s:
            n = min(32 << 20, s - p); f.write(get(o + p, n)); p += n
    os.replace(dst + '.part', dst); return w
t0 = time.time(); done = 0
with ThreadPoolExecutor(8) as ex:
    for w in ex.map(job, [w for w in todo if w in index]):
        done += 1
        if done % 25 == 0: print('got', done, round(time.time() - t0), 's', flush=True)
print('DONE', len([w for w in want if os.path.exists(os.path.join(outdir, w))]), '/', len(want), flush=True)

