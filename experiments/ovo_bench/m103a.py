"""ovo-103 (1) early-full on any Qwen3.5 size (MEMC_MODEL): the first half of the full-attention layers keep ALL KV (no budget, never evicted),
the second half keep only prefix + recent window (as B1-like), during encoding and at question time. Stream settings as ovo-100
(2 fps, 1-s chunks, recent window WN, same prompt and answer suffix, question at the stream end). Implemented as m100lib.stream100 with
factor BIG on the first-half layers (capacity >= all old tokens, so nothing is evicted) and the use-scoring skipped for those layers
(scores are only used for eviction). --confs early[:full:b1]; full / b1 reruns are for the identity check against ovo-100 / ovo-102."""
import os, sys, json, time, argparse, inspect
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r103/early'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--confs', default='early')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m100lib import *
import m100lib
BIG = 10 ** 6
src = inspect.getsource(m100lib.stream100).replace('def stream100(', 'def stream103(').replace("if FACL_[j] == 0: continue", "if FACL_[j] == 0 or FACL_[j] >= BIG: continue")
assert 'FACL_[j] >= BIG' in src; m100lib.BIG = BIG; exec(src, m100lib.__dict__); stream103 = m100lib.stream103
TAG = os.path.basename(os.environ['MEMC_MODEL']); OD = f'{B}/{args.outdir}/{TAG}'; os.makedirs(OD, exist_ok=True)
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
H = NL // 2; CONF = {'early': [BIG] * H + [0] * (NL - H), 'b1': [2] * H + [0] * (NL - H)}; CN = args.confs.split(':')
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, lens=False, scorer=lscore)[0]]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); SID = {i: suffix(QALL[i], post_q) for i in qs}; LG = {i: {} for i in qs}; info = {}
    with torch.no_grad():
        if 'full' in CN:
            t1 = time.time(); cf = full_encode(S, VCc); tim['full'] = round(time.time() - t1, 1)
            for i in qs: LG[i]['full'] = rd(cf, mp, SID[i])
            del cf; torch.cuda.empty_cache()
        for nm in [x for x in CN if x in CONF]:
            nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]
            t1 = time.time(); cache, lay, st = stream103(S, int(SIDX[v]), VCc, nsched, [0] * nC, facl=CONF[nm]); tim[nm] = round(time.time() - t1, 1)
            for i in qs: LG[i][nm] = rd(cache, mp, SID[i])
            info[nm] = dict(lay=lay, budget=st, entries=[int(cache.layers[li].keys.shape[2]) for li in FULL]); del cache; torch.cuda.empty_cache()
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, sec=tim, info=info, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in rows[0]['lg']}
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'GB', vrow['gb_peak'], 'right', right, 'entries', {k: x['entries'] for k, x in info.items()}, flush=True)
    del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('model', TAG, 'full layers', FULL, 'confs', CN, 'part', args.part, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
if not args.smoke: open(f'{OD}/.part{args.part}', 'w').write('done')
print('ALL_DONE', flush=True)
