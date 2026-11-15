"""T001 (ovo-115): evaluate paired full KV and B1 reads on LVBench."""
import os, sys, json, time, argparse, hashlib
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', required=True); ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--vlist', type=Path)
ap.add_argument('--confs', choices=('full:b1', 'full', 'b1'), default='full:b1')
args = ap.parse_args()
if not 0 <= args.part < args.nparts:
    ap.error('--part must be in [0, --nparts)')
if args.smoke and 'smoke' not in args.outdir:
    ap.error('smoke output requires a path containing smoke')
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m100lib import *

if os.environ.get('MEMC_DEVMAP') == 'balanced':
    from m115multi import stream100
if os.environ.get('T001_SLICE_ANSWER_CACHE') == '1':
    from m115answer import qpass
OD = Path(B) / args.outdir
OD.mkdir(parents=True, exist_ok=True)
SCRIPT_MD5 = hashlib.md5(Path(__file__).read_bytes()).hexdigest()
VALL = json.loads(args.vlist.read_text()) if args.vlist else json.loads((Path(B) / 'data/qsel51.json').read_text())['videos']
if not isinstance(VALL, list) or not VALL or len(set(VALL)) != len(VALL):
    ap.error('video list must be a nonempty JSON list of unique video IDs')
SIDX = json.loads((Path(B) / 'r47_seed_index.json').read_text())
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
CONF = {'b1': [2] * (NL // 2) + [0] * (NL - NL // 2)}
reads = args.confs.split(':')
if reads != ['full', 'b1'] and not args.smoke:
    ap.error('full benchmark runs must pair full and b1')
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, lens=False, scorer=lscore)[0]]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); SID = {i: suffix(QALL[i], post_q) for i in qs}; LG = {i: {} for i in qs}
    with torch.no_grad():
        NF = None
        full_cache_devices = []
        info = {}
        if 'full' in reads:
            t1 = time.time(); cf = full_encode(S, VCc); tim['full'] = round(time.time() - t1, 1); NF = cf.layers[FULL[0]].keys.shape[2]
            full_cache_devices = [str(cf.layers[layer].keys.device) for layer in FULL]
            for i in qs: LG[i]['full'] = rd(cf, mp, SID[i])
            del cf; torch.cuda.empty_cache()
        for nm, fl in CONF.items():
            if nm not in reads:
                continue
            nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]
            t1 = time.time(); cache, lay, st = stream100(S, int(SIDX[v]), VCc, nsched, [0] * nC, facl=fl); tim[nm] = round(time.time() - t1, 1)
            for i in qs: LG[i][nm] = rd(cache, mp, SID[i])
            info[nm] = dict(lay=lay, budget=st, entries=[int(cache.layers[li].keys.shape[2]) for li in FULL]); del cache; torch.cuda.empty_cache()
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, full_tokens=NF, sec=tim, info=info, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    vrow.update(
        model=os.environ.get('MEMC_MODEL'), FULL=FULL, CONF=CONF, script_md5=SCRIPT_MD5,
        full_cache_devices=full_cache_devices,
        slice_answer_cache=os.environ.get('T001_SLICE_ANSWER_CACHE') == '1',
        gb_peak_per_device={
            str(device): round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
            for device in range(torch.cuda.device_count())
        },
    )
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in rows[0]['lg']}
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'GB', vrow['gb_peak'], 'right', right, 'entries', {k: x['entries'] for k, x in info.items()}, 'budget', {k: x['budget'] for k, x in info.items()}, flush=True)
    del S, VCc; torch.cuda.empty_cache()
    for device in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(device)
print('model', os.environ.get('MEMC_MODEL'), 'full layers', FULL, 'part', args.part, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE', flush=True)
