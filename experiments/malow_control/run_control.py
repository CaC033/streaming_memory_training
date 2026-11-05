import os, sys, json
MODE = os.environ['HISTORY_MODE']          # orig | black | swap
NP = int(os.environ.get('NPARTS', 1)); PARTSET = {int(x) for x in os.environ.get('PARTS', os.environ.get('PART', '0')).split(',')}; PART = min(PARTSET)
import numpy as np
import malow.video.ovo as ovo
_orig = ovo.load_base_last_2seconds_c2l_video_frames_with_timestamps
_FC = os.environ.get('FRAME_CACHE')
if _FC:
    from functools import lru_cache
    from PIL import Image as _Im
    @lru_cache(maxsize=4)
    def _load_cache(vid):
        z = np.load(os.path.join(_FC, vid + '.npz'))
        return [_Im.fromarray(x) for x in z['enc']], [_Im.fromarray(x) for x in z['base']], z['enc_times'].tolist(), z['base_times'].tolist(), float(z['term'])
    def _orig(video_path, enc_n, base_n, *a, **k):
        e, b, et, bt, term = _load_cache(os.path.basename(os.path.realpath(video_path))[:-4])
        return list(e), list(b), list(et), list(bt), term
DONOR = json.load(open(os.environ['DONOR_MAP'])) if MODE == 'swap' else {}
LOG = []
def _black(frames):
    out = []
    for f in frames:
        if hasattr(f, 'zero_') and hasattr(f, 'clone'): out.append(f.clone().zero_())
        elif isinstance(f, np.ndarray): out.append(np.zeros_like(f))
        elif hasattr(f, 'size') and hasattr(f, 'mode'):
            from PIL import Image; out.append(Image.new(f.mode, f.size))
        else: raise TypeError(type(f))
    return out
def patched(video_path, enc_n, base_n, *a, **k):
    e, b, et, bt, term = _orig(video_path, enc_n, base_n, *a, **k)
    info = dict(video=os.path.basename(video_path), n_enc=len(e), n_base=len(b), frame_type=type(e[0]).__name__ if len(e) else None)
    if MODE == 'black':
        e = _black(e)
    elif MODE == 'blind':
        e = _black(e); b = _black(b)
    elif MODE == 'swap':
        d = DONOR[os.path.basename(video_path)]
        e2, _, et2, _, term2 = _orig(os.path.join(os.path.dirname(video_path), d), enc_n, base_n, *a, **k)
        e, et, term = e2, et2, term2; info.update(donor=d, n_enc_donor=len(e2))
    LOG.append(info)
    return e, b, et, bt, term
def patched_nt(*a, **k):
    e, b, _, _, _ = patched(*a, **k); return e, b
ovo.load_base_last_2seconds_c2l_video_frames_with_timestamps = patched
ovo.load_base_last_2seconds_c2l_video_frames = patched_nt
ovo.init_distributed = lambda: (0, 0, 1)

if os.environ.get('SKIP_MISSING'):
    from pathlib import Path as _P
    def _rvp(doc, video_root, round_idx=None):
        return str(_P(video_root) / f"{doc['id']}.mp4")
    ovo.resolve_video_path = _rvp
    _keep = lambda u: os.path.exists(u.video_path)
else:
    _keep = lambda u: True
ovo.shard_units = lambda units, rank, ws: [u for i, u in enumerate([u for u in units if _keep(u)]) if i % NP in PARTSET]
if os.environ.get('IDS'):
    _IDS = [int(x) for x in os.environ['IDS'].split(':')]
    _ord = {v: k for k, v in enumerate(_IDS)}
    ovo.shard_units = lambda units, rank, ws: sorted([u for u in units if int(u.doc['id']) in _ord], key=lambda u: _ord[int(u.doc['id'])])[:int(os.environ.get('MAX_UNITS', 10**9))]
sys.argv = ['malow.video.ovo'] + sys.argv[1:]
try:
    ovo.main()
finally:
    out = [a for a in sys.argv if a.startswith('--output-dir')]
    od = sys.argv[sys.argv.index('--output-dir') + 1]
    os.makedirs(od, exist_ok=True); json.dump(LOG, open(os.path.join(od, 'history_log.json'), 'w'))

