"""ovo-90 LVBench evaluation (no training on LVBench): ovo-51's 20 videos / 314 q. One carved B1 stream per video, carved exactly for the
evaluated m (cap 512: nsec = m*min(#tiles so far, 512//m)); segments = ovo-83 30-s WeMM tiles (results/r83/v), isolated KV of the m soft tokens (stream prompt
prefix + m tokens), K re-rotated to the tile's stream position (max position after the tile's last chunk + 1), adjacent merge to 512//m
groups, log(count) + per-layer bias. Reads: none / trained own / trained other-video (next video in qsel51 order, as ovo-88) /
untrained ovo-85 projector (bias 0)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r90/lvb'); ap.add_argument('--ckpt', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--m', type=int, default=8)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
OD = f'{B}/{args.outdir}'; os.makedirs(f'{OD}/v', exist_ok=True); M, CAPSEG = args.m, 512
SEL = json.load(open(f'{B}/data/qsel51.json')); VALL = SEL['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
ck = torch.load(f'{B}/{args.ckpt}', map_location='cpu'); PT = Proj(float(ck['VIS_RMS']), M).to(DEV); PT.load_state_dict({k: v.float() for k, v in ck['proj'].items()}); PT.eval()
BT = ck['bvec'].to(DEV); P0 = load_proj(f'{B}/results/r85/ckpt/abl_distill.pt', M); P0.eval()
def tiles(v, nC):
    z = np.load(f'{B}/results/r83/v/{v}.npz'); T = [(int(a), int(b)) for a, b in z['tiles']]; W = z['tile'].astype(np.float32)
    keep = [t for t, (a, b) in enumerate(T) if b <= nC]; return [T[t] for t in keep], W[keep]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; assert int(ck['m']) == M; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    T, Wo = tiles(v, nC); u = VALL[(VALL.index(v) + 1) % len(VALL)]; zu = np.load(f'{B}/results/r83/v/{u}.npz'); Wu = zu['tile'].astype(np.float32); Wx = Wu[np.arange(len(T)) % len(Wu)]
    kends = [b - 1 for a, b in T]; tpos = torch.tensor([maxpos(S, ke) + 1 for ke in kends], device=DEV)
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, M, CAPSEG)
    t1 = time.time(); cache, lay, st = stream90(S, int(SIDX[v]), VCc, nsched, nsec); tim['stream'] = round(time.time() - t1, 1)
    pre = S['ids'][:P]; go = merge_groups(Wo, CAPSEG // M); gx = merge_groups(Wx, CAPSEG // M)
    with torch.no_grad():
        SEC = {'own': section(iso_kv(PT(torch.from_numpy(Wo).to(DEV)), pre, tpos), go, BT), 'other': section(iso_kv(PT(torch.from_numpy(Wx).to(DEV)), pre, tpos), gx, BT),
               'untrained': section(iso_kv(P0(torch.from_numpy(Wo).to(DEV)), pre, tpos), go, None)}
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); rows = []; t1 = time.time()
    with torch.no_grad():
        for i in qs:
            x = QALL[i]; sid = suffix(x, post_q); lg = {'none': qpass(cache, mp, sid, lens=False, scorer=lscore)[0].cpu().tolist()}
            for k, (E, BZ) in SEC.items(): lg[k] = qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0].cpu().tolist()
            if args.smoke: lg['none_again'] = qpass(cache, mp, sid, lens=False, scorer=lscore)[0].cpu().tolist()
            rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], nC=nC, lg={k: [round(float(a), 4) for a in l] for k, l in lg.items()}))
    tim['reads'] = round(time.time() - t1, 1)
    info = dict(budget=st, lay=lay, ntiles=len(T), groups_own=len(go), groups_other=len(gx), seg_entries_end=nsec[-1], bias=[round(float(b), 4) for b in BT])
    vrow = dict(kind='video', video=v, nC=nC, P=P, sec=tim, info=info, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/v/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/v/{v}.jsonl.tmp', f'{OD}/v/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in rows[0]['lg']}
    print(v, 'chunks', nC, 'q', len(qs), 'times', tim, 'total', round(time.time() - t0, 1), 'right', right, 'info', {k: info[k] for k in ('ntiles', 'groups_own', 'seg_entries_end')}, 'budget', st, flush=True)
    del S, VCc, cache, SEC; torch.cuda.empty_cache()
print('part', args.part, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/v/{v}.jsonl'): one(v)
print('ALL_DONE', flush=True)
