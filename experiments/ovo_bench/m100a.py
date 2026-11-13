"""ovo-100 stage 1 on LVBench (ovo-51's 20 videos / 314 q), Qwen3.5-2B (MEMC_MODEL), no segments, no training.
Stream settings as 9B: 2 fps, 1-s chunks, 8,192 entries per full-attention layer including the 1,024 recent window.
Reads (question at the stream end position): full = all KV; perhead = per-head retention in all 6 full-attention layers (factor 1);
b1 = long store only in the first 3 full-attention layers (factor 2, budget moved there), layers 4-6 keep prefix + recent window;
qonly = prompt prefix only."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r100/s1lvb'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m100lib import *
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True)
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
CONF = {'perhead': [1] * NL, 'b1': [2] * (NL // 2) + [0] * (NL - NL // 2)}
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, lens=False, scorer=lscore)[0]]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); SID = {i: suffix(QALL[i], post_q) for i in qs}; LG = {i: {} for i in qs}
    with torch.no_grad():
        c0 = fwd(S, 0, P, None)
        for i in qs: LG[i]['qonly'] = rd(c0, mp, SID[i])
        del c0
        t1 = time.time(); cf = full_encode(S, VCc); tim['full'] = round(time.time() - t1, 1); NF = cf.layers[FULL[0]].keys.shape[2]
        for i in qs: LG[i]['full'] = rd(cf, mp, SID[i])
        del cf; torch.cuda.empty_cache(); info = {}
        for nm, fl in CONF.items():
            nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]
            t1 = time.time(); cache, lay, st = stream100(S, int(SIDX[v]), VCc, nsched, [0] * nC, facl=fl); tim[nm] = round(time.time() - t1, 1)
            for i in qs: LG[i][nm] = rd(cache, mp, SID[i])
            info[nm] = dict(lay=lay, budget=st, entries=[int(cache.layers[li].keys.shape[2]) for li in FULL]); del cache; torch.cuda.empty_cache()
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, full_tokens=NF, sec=tim, info=info, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in rows[0]['lg']}
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'GB', vrow['gb_peak'], 'right', right, 'entries', {k: x['entries'] for k, x in info.items()}, 'budget', {k: x['budget'] for k, x in info.items()}, flush=True)
    del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('model', os.environ.get('MEMC_MODEL'), 'full layers', FULL, 'part', args.part, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
if not args.smoke: open(f'{OD}/.part{args.part}', 'w').write('done')
print('ALL_DONE', flush=True)
