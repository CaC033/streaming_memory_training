"""ovo-143 WeMM encoding of the data/panda300 transcodes. The model, run(), vconv(), run_text() and the decode rule are m133w.py's (= m111w.py; instruction
'Understand the content of the provided video.', 2 fps, all frames of the 30-s segment, min_pixels 4*32*32, max_pixels 256*32*32, frame-bundle grid
expansion), exec'd from m133w.py's own source up to its selection line. Segments [a, min(a+30, end)) from 0, as m133w.
MODE=prefix (default): end E = min(nC, ceil(max evidence end / 30) * 30) over the video's questions of data/panda300/qa143.json whose evidence starts
before nC (nC = frames // 2 of the 2-fps transcode) -> results/r143/tiles/<yid>.npz (tiles, tile, kend, nC, E); plus the multiple-choice texts of those
questions with the ovo-101 template (as m133w) -> results/r143/text/<yid>.npz (ids, tq, tqo, nopt).
MODE=whole (default, lead 2026-11-17 chose A): end = nC, the whole video, same files and fields (E = nC).
MODE=full: the rest [E, nC) only, appended to the prefix file -> results/r143/tiles_full/<yid>.npz (same fields, E = nC).
Parts: videos sorted by planned seconds and assigned greedily (as m133w); args --part / --nparts; existing outputs are skipped."""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = open(f'{HERE}/m133w.py').read()
CUT = "SEL = json.load(open(f'{B}/' + (os.environ.get('M111_SEL') or 'data/vmt/sel.json'))); QT = {}"
assert SRC.count(CUT) == 1; exec(compile(SRC.split(CUT)[0], f'{HERE}/m133w.py', 'exec'), globals())
MODE = os.environ.get('MODE', 'whole'); P3D = f'{B}/data/panda300'
TD = f'{B}/results/r143/tiles' + ('_smoke' if args.smoke else ''); XD = f'{B}/results/r143/text' + ('_smoke' if args.smoke else ''); FD = f'{B}/results/r143/tiles_full'
for d_ in (TD, XD, FD): os.makedirs(d_, exist_ok=True)
QT = {}
for x in json.load(open(f'{P3D}/qa143.json')): QT.setdefault(x['yid'], []).append(x)
DUR = {}
for l in open(f'{B}/results/r143/dur.txt'):
    p = l.split()
    if len(p) >= 3: h, m, s = p[2].split(':'); DUR[p[0]] = int(h) * 3600 + int(m) * 60 + float(s)
def plan(y): mb = max(x['ev'][1] for x in QT[y]); return DUR[y] if MODE in ('full', 'whole') else min(DUR[y], math.ceil(mb / 30) * 30)
SEL = sorted([y for y in QT if y in DUR], key=lambda y: (-plan(y), y)); load_ = [0.0] * max(1, args.nparts); asg = [[] for _ in range(max(1, args.nparts))]
for y in SEL: j_ = int(np.argmin(load_)); asg[j_].append(y); load_[j_] += plan(y)
todo = SEL[-2:] if args.smoke else asg[args.part]
done_ = (lambda y: os.path.exists(f'{FD}/{y}.npz')) if MODE == 'full' else (lambda y: os.path.exists(f'{TD}/{y}.npz') and os.path.exists(f'{XD}/{y}.npz'))
_tw = time.time()
while time.time() - _tw < 1200 and any(not os.path.exists(f'{P3D}/v2/{y}.mp4') for y in todo if not done_(y)): time.sleep(30)   # transcodes still running
miss = [y for y in todo if not os.path.exists(f'{P3D}/v2/{y}.mp4')]; todo = [y for y in todo if not done_(y) and y not in miss]
print('MODE', MODE, 'part', args.part, 'of', args.nparts, 'videos', len(todo), 'missing transcodes', miss, 'planned sec', round(sum(plan(y) for y in todo)), flush=True)
def dec_range(p, k0, k1):
    """frames of seconds [k0, k1) exactly as m133w.dec_path (2 frames per second, index min(n-1, 2k+d), size from smart_resize of the first frame)."""
    vr0 = VideoReader(p, ctx=dcpu(0)); h, w = vr0[0].shape[:2]; n = len(vr0); del vr0
    H, W = smart_resize(h, w, factor=32, min_pixels=VK_MAIN['min_pixels'], max_pixels=VK_MAIN['max_pixels'])
    vr = VideoReader(p, ctx=dcpu(0), width=W, height=H); nC = n // 2; k1 = nC if k1 is None else min(k1, nC); idx = [min(n - 1, 2 * k + d) for k in range(k0, k1) for d in (0, 1)]
    return (np.concatenate([vr.get_batch(idx[i:i + 240]).asnumpy() for i in range(0, len(idx), 240)], 0) if idx else None), nC, k1
def span(y):
    """(k0, k1) seconds to decode; k1 None = to nC; for prefix the end needs nC first (cheap: frame count only)."""
    if MODE == 'whole': return 0, None
    if MODE == 'full': z = np.load(f'{TD}/{y}.npz'); return int(z['E']), None
    vr0 = VideoReader(f'{P3D}/v2/{y}.mp4', ctx=dcpu(0)); nC = len(vr0) // 2; del vr0
    qs = [x for x in QT[y] if x['ev'][0] < nC]; mb = max(min(x['ev'][1], nC) for x in qs) if qs else 0; return 0, min(nC, math.ceil(mb / 30) * 30)
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); job = lambda y: (lambda s: dec_range(f'{P3D}/v2/{y}.mp4', s[0], s[1]) + (s[0],))(span(y)); fut = {0: EX.submit(job, todo[0])} if todo else {}
for j, y in enumerate(todo):
    t0 = time.time(); F, nC, k1, k0 = fut.pop(j).result(); tw = time.time() - t0
    if j + 1 < len(todo): fut[j + 1] = EX.submit(job, todo[j + 1])
    T = [(a, min(a + 30, k1)) for a in range(k0, k1, 30)]; t1 = time.time()
    V = torch.cat([run([vconv(F[2 * (a - k0):2 * (b - k0)])]) for a, b in T]) if T else torch.zeros(0, 2048); te = time.time() - t1; t1 = time.time(); nmc = 0
    if MODE in ('prefix', 'whole'):
        mc = [q for q in QT[y] if q['ev'][0] < nC]; nmc = len(mc); tq, tqo, nopt = [], [], []
        for q in mc:
            e = run_text([f"{INST_Q} {q['question']}"] + [f"{INST_Q} {q['question']} {o}" for o in q['options']]); tq.append(e[0]); tqo.append(e[1:]); nopt.append(len(q['options']))
        np.savez(f'{XD}/{y}.tmp.npz', ids=np.array([q['id'] for q in mc]), tq=torch.stack(tq).numpy().astype(np.float16), tqo=torch.cat(tqo).numpy().astype(np.float16), nopt=np.array(nopt))
        os.replace(f'{XD}/{y}.tmp.npz', f'{XD}/{y}.npz')
        np.savez(f'{TD}/{y}.tmp.npz', tiles=np.array(T), tile=V.numpy().astype(np.float16), kend=np.array([b - 1 for a, b in T]), nC=nC, E=k1); os.replace(f'{TD}/{y}.tmp.npz', f'{TD}/{y}.npz')
    else:
        z = np.load(f'{TD}/{y}.npz'); TT = [tuple(t) for t in z['tiles']] + T
        np.savez(f'{FD}/{y}.tmp.npz', tiles=np.array(TT), tile=np.concatenate([z['tile'], V.numpy().astype(np.float16)]), kend=np.array([b - 1 for a, b in TT]), nC=nC, E=nC); os.replace(f'{FD}/{y}.tmp.npz', f'{FD}/{y}.npz')
    print(json.dumps(dict(yid=y, mode=MODE, nC=nC, k0=k0, end=k1, ntiles=len(T), n_mc=nmc, decode_wait=round(tw, 1), encode=round(te, 1), texts=round(time.time() - t1, 1), gpu=torch.cuda.get_device_name(0))), flush=True)
    del F
print('ALL_DONE', flush=True)
