import requests, os, sys, time, json
import pandas as pd
X = os.environ['X']
URL = 'https://huggingface.co/datasets/zhuomingliu/MaLoW_others/resolve/6ed5b7129b966c22535a988d7ba20cc320f7abea/ovobench-2fps-min64.tar'
bw = pd.read_parquet(f'{X}/data/ovo-annotations/backward/test-00000-of-00001.parquet')
want = set(f"{i}.mp4" for i in bw['id']); outdir = f'{X}/data/ovo_chunked_2fps'; os.makedirs(outdir, exist_ok=True)
S = requests.Session(); final = [None, 0]
def url():
    if final[0] is None or time.time() - final[1] > 1500:
        r = S.head(URL, allow_redirects=True, timeout=60); final[0] = r.url; final[1] = time.time(); final.append(int(r.headers.get('content-length', 0)))
    return final[0]
def get(off, n):
    out = b''
    while n > 0:
        take = min(n, 64 << 20)
        for a in range(8):
            try:
                r = S.get(url(), headers={'Range': f'bytes={off}-{off+take-1}'}, timeout=180); d = r.content
                if len(d) == take: break
                final[0] = None
            except Exception as e: print('retry', a, e, flush=True); final[0] = None; time.sleep(5)
        assert len(d) == take; out += d; off += take; n -= take
    return out
have = {w for w in want if os.path.exists(os.path.join(outdir, w))}
off = 0; k = 0; t0 = time.time(); names = []
while not want <= have:
    h = get(off, 512)
    if h == b'\0' * 512: break
    name = h[0:100].rstrip(b'\0').decode(); size = int(h[124:136].rstrip(b'\0 ').decode() or '0', 8); typ = h[156:157]
    if typ == b'L':  # GNU long name
        name = get(off + 512, size).rstrip(b'\0').decode(); off += 512 + ((size + 511) // 512) * 512
        h = get(off, 512); size = int(h[124:136].rstrip(b'\0 ').decode() or '0', 8)
    k += 1
    if k < 5: print('member', name, size, flush=True)
    if k % 200 == 0: print('hdr', k, name, round(off / 1e9, 1), 'GB', round(time.time() - t0), 's', len(have), '/', len(want), flush=True)
    base = os.path.basename(name)
    if '/chunked_videos/' in name and base in want and base not in have:
        dst = os.path.join(outdir, base)
        with open(dst + '.part', 'wb') as f:
            p = 0
            while p < size:
                n = min(64 << 20, size - p); f.write(get(off + 512 + p, n)); p += n
        os.replace(dst + '.part', dst); have.add(base)
    off += 512 + ((size + 511) // 512) * 512
print('DONE', len(have), '/', len(want), 'missing', sorted(want - have)[:20], flush=True)

