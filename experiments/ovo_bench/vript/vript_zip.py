"""ovo-104 data: read single members of Vript zips on the HF hub with HTTP Range requests (no full-zip download)."""
import io, os, zipfile, requests, json, time
BASE = 'https://huggingface.co/datasets/Mutonix/Vript/resolve/main/'
class RangeFile(io.RawIOBase):
    def __init__(s, path, block=8 << 20):
        s.sess = requests.Session(); r = s.sess.head(BASE + path, allow_redirects=True, timeout=60); r.raise_for_status()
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
