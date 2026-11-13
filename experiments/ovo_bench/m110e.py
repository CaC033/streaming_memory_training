"""ovo-110: m104e.py with the key/value LoRA of m110lora.py, active only in the segment writes (the side forward in the stream hook); loaded
from the checkpoint keys lora.* (absent -> B = 0). --lora_rand S: set B ~ N(0, S) (smoke check 1). --cmp DIR: compare every read with DIR/<vid>.jsonl.
ovo-104 LVBench evaluation (ovo-51's 20 videos / 314 q, Qwen3.5-2B, stream settings, prompt and answer suffix as ovo-100/103).
One job per video, all reads in the same job:
 base         = B1-like stream without a segment section (as ovo-103 b1), full system
 carved_none  = B1-like stream with the segment budget carved out (512 entries/layer as training), no section
 own          = carved stream + section of this video's WeMM-2B 30-s segments (results/r101/r83v), written at each segment end by a side
                forward from the current stream state with the trained projector; full system (detail store + section + recent window)
 other        = same slots, segments of the next video in the list (cycled to the same count)
 masked_own / masked_other / masked_none = detail store masked (prompt prefix + recent window, DeltaNet stream-end state) + own / other / no section
 qonly        = prompt prefix only, question at the stream end position (as ovo-100)
Merged group = mean of its segments' KV (smallest-summed-count adjacent merge, at most 51 groups)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--ckpt', default='results/r104/train/final.pt'); ap.add_argument('--outdir', default='results/r104/lvb'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--lora_rand', type=float, default=0.0); ap.add_argument('--cmp', default='')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); TL = f'{B}/results/r101/r83v/v'
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
def load110(path):
    ck = torch.load(path, map_location='cpu'); lsd = {k: ck.pop(k) for k in list(ck) if k.startswith('lora.')}; sc = float(ck.pop('VIS_RMS'))
    p = Proj100(sc).to(DEV); p.load_state_dict({k: v.float() for k, v in ck.items()}); return p, LZ.load(lsd)
proj, NLORA = load110(f'{B}/{args.ckpt}'); proj.eval()
if args.lora_rand > 0:
    gB = torch.Generator().manual_seed(1101)
    for m in LZ.LORA['mods'].values(): m.B.data.copy_((torch.randn(m.B.shape, generator=gB) * args.lora_rand).to(m.B.device))
print('LoRA tensors loaded', NLORA, 'B random std', args.lora_rand, flush=True)
def rd(cache, mp, sid, E=None, BZ=None): return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}; VCc = vision_all(S)
    z = np.load(f'{TL}/{v}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; kends = [b - 1 for a, b in T30]; nT = len(kends)
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; zu = np.load(f'{TL}/{u}.npz'); Wx = zu['tile'].astype(np.float32)[np.arange(nT) % len(zu['tile'])]
    with torch.no_grad(): SOFT = {'own': proj(torch.from_numpy(z['tile'].astype(np.float32)).to(DEV)), 'other': proj(torch.from_numpy(Wx).to(DEV))}
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); SID = {i: suffix(QALL[i], post_q) for i in qs}; LG = {i: {} for i in qs}
    RAW = {k: [None] * nT for k in SOFT}; SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            for src in SOFT:
                with LZ.on(): lm(inputs_embeds=torch.cat([EV[:1], SOFT[src][t], EV[1:]])[None], position_ids=p, past_key_values=cache, use_cache=True)
                RAW[src][t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                set_lin(cache, st_lin)
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; SM = {}
    with torch.no_grad():
        c0 = fwd(S, 0, P, None)
        for i in qs: LG[i]['qonly'] = rd(c0, mp, SID[i])
        del c0
        t1 = time.time(); cb, lay0, st0 = stream100(S, int(SIDX[v]), VCc, nsched, [0] * nC); tim['base'] = round(time.time() - t1, 1)
        for i in qs: LG[i]['base'] = rd(cb, mp, SID[i])
        del cb; torch.cuda.empty_cache()
        nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
        if args.smoke:
            cR, _, _ = stream100(S, int(SIDX[v]), VCc, nsched, nsec); KR = {li: (cR.layers[li].keys.clone(), cR.layers[li].values.clone()) for li in FULL}; LR = lin_states(cR); del cR
        t1 = time.time(); cache, lay, st = stream100(S, int(SIDX[v]), VCc, nsched, nsec, hook=hook); tim['carved'] = round(time.time() - t1, 1)
        if args.smoke:
            SM['stream_kv_bitwise_with_vs_without_side'] = all(torch.equal(cache.layers[li].keys, KR[li][0]) and torch.equal(cache.layers[li].values, KR[li][1]) for li in FULL)
            L2_ = lin_states(cache); SM['deltanet_bitwise'] = all(torch.equal(L2_[i][0], LR[i][0]) and torch.equal(L2_[i][1], LR[i][1]) for i in LR); del KR, LR
        del VCc; G = groups_for(nT)
        SEC = {k: sec_mean({li: torch.cat([RAW[k][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[k][t][li][1] for t in range(nT)]) for li in FULL}, G) for k in SOFT}
        for i in qs:
            LG[i]['carved_none'] = rd(cache, mp, SID[i])
            for k in SOFT: LG[i][k] = rd(cache, mp, SID[i], *SEC[k])
        set_kv(cache, masked_kv(cache, lay))
        for i in qs:
            LG[i]['masked_none'] = rd(cache, mp, SID[i])
            for k in SOFT: LG[i]['masked_' + k] = rd(cache, mp, SID[i], *SEC[k])
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    if args.cmp:
        RC = {r['id']: r for r in map(json.loads, open(f'{B}/{args.cmp}/{v}.jsonl')) if r['kind'] == 'q'}; GC = [r for r in map(json.loads, open(f'{B}/{args.cmp}/{v}.jsonl')) if r['kind'] == 'video'][0]['gpu']
        SM['cmp_gpu'] = [GC, torch.cuda.get_device_name(0)]
        SM['cmp_bitwise_equal'] = {k: all(LG[i][k] == RC[i]['lg'][k] for i in qs) for k in LG[qs[0]]}
        SM['cmp_max_letter_diff'] = {k: max(max(abs(a - b) for a, b in zip(LG[i][k], RC[i]['lg'][k])) for i in qs) for k in LG[qs[0]]}
    vrow = dict(kind='video', video=v, other=u, nC=nC, nT=nT, G=len(G), sec=tim, budget=dict(base=st0['over_base_max'], carved=st['over_base_max']), smoke=SM,
                gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'right', {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in rows[0]['lg']}, 'smoke', SM, flush=True)
    del S, cache, RAW, SEC; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ckpt', args.ckpt, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
if not args.smoke: open(f'{OD}/.part{args.part}', 'w').write('done')
print('ALL_DONE', flush=True)
