"""ovo-116 LVBench (2026-11-14) = m111e.py's stream, writes and reads (ovo-51's 20 videos / 314 questions, 8K detail store, section merged to at
most 51 groups, question at the stream end), with both ovo-116 arms read from ONE carved stream per video: the projector is the frozen
ovo-104 caption-aligned final.pt (same for both arms); the side forward at every segment end writes own / other soft tokens once per arm
(arm A: its checkpoint's LoRA, B = 0; arm B: its trained LoRA). Reads (keys '<arm>:<read>', arm in A / B): own / other / mean (mean =
per-position mean over the final groups of K and V), masked_own / masked_other (detail store masked); shared: carved_none, masked_none,
qonly. Attention probe of the own read (last prompt token, per layer, head and group) -> <video>.att.npz per arm. The no-carve 'base'
stream of m111e is not run. Smoke on the first video of each job: arm A checkpoint LoRA B = 0; with the gates set to 0, every section read
of both arms equals carved_none bitwise (first 3 questions)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--ckpt', default='results/r104/warm/final.pt'); ap.add_argument('--outdir', default='results/r116/lvb'); ap.add_argument('--arms', default='results/r116/train/armA/val_step50.pt+results/r116/train/armB/val_step50.pt'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--lora_rand', type=float, default=0.0); ap.add_argument('--cmp', default=''); ap.add_argument('--gate_rand', type=float, default=0.0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m111g as MG
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); TL = f'{B}/results/r101/r83v/v'
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
def load110(path):
    ck = torch.load(path, map_location='cpu'); lsd = {k: ck.pop(k) for k in list(ck) if k.startswith('lora.')}; gsd = {k: ck.pop(k) for k in list(ck) if k.startswith('gate.')}; sc = float(ck.pop('VIS_RMS')); MG.gate_load(gsd)
    p = Proj100(sc).to(DEV); p.load_state_dict({k: v.float() for k, v in ck.items()}); return p, LZ.load(lsd)
proj, NLORA = load110(f'{B}/{args.ckpt}'); proj.eval()
if args.lora_rand > 0:
    gB = torch.Generator().manual_seed(1101)
    for m in LZ.LORA['mods'].values(): m.B.data.copy_((torch.randn(m.B.shape, generator=gB) * args.lora_rand).to(m.B.device))
if args.gate_rand > 0:
    gG = torch.Generator().manual_seed(1112)
    with torch.no_grad(): MG.GATE['g'].copy_((torch.randn(MG.GATE['g'].shape, generator=gG) * args.gate_rand).to(DEV))
GATES = [[round(float(x), 5) for x in row] for row in MG.GATE['g'].detach().cpu()]; GZERO = bool((MG.GATE['g'] == 0).all())
print('LoRA tensors loaded', NLORA, 'B random std', args.lora_rand, 'gate all zero', GZERO, 'gate absmax', float(MG.GATE['g'].abs().max()), flush=True)
def rd(cache, mp, sid, E=None, BZ=None): return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]

ARMS = {X: torch.load(f'{B}/{p}', map_location='cpu', weights_only=False) for X, p in zip(('A', 'B'), args.arms.split('+'))}
ALORA = {X: {k: v for k, v in ck.items() if k.startswith('lora.')} for X, ck in ARMS.items()}; AGATE = {X: {k: v for k, v in ck.items() if k.startswith('gate.')} for X, ck in ARMS.items()}
FINAL = torch.load(f'{B}/{args.ckpt}', map_location='cpu', weights_only=False)
assert all(all(torch.equal(ck[k], FINAL[k]) for k in FINAL if k != 'VIS_RMS') for ck in ARMS.values()), 'arm projector != final.pt'
G0 = MG.GATE['g'].detach().clone(); FIRST = [True]
def use_arm(X): LZ.load(ALORA[X]); MG.gate_load(AGATE[X])
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}; VCc = vision_all(S)
    z = np.load(f'{TL}/{v}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; kends = [b - 1 for a, b in T30]; nT = len(kends)
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; zu = np.load(f'{TL}/{u}.npz'); Wx = zu['tile'].astype(np.float32)[np.arange(nT) % len(zu['tile'])]
    with torch.no_grad(): SOFT = {'own': proj(torch.from_numpy(z['tile'].astype(np.float32)).to(DEV)), 'other': proj(torch.from_numpy(Wx).to(DEV))}
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); SID = {i: suffix(QALL[i], post_q) for i in qs}; LG = {i: {} for i in qs}
    KEYS = [(X, src) for X in ('A', 'B') for src in SOFT]; RAW = {k: [None] * nT for k in KEYS}; SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for X in ('A', 'B'):
            LZ.load(ALORA[X])
            for t in SIDE_AT[k]:
                for src in SOFT:
                    with LZ.on(): lm(inputs_embeds=torch.cat([EV[:1], SOFT[src][t], EV[1:]])[None], position_ids=p, past_key_values=cache, use_cache=True)
                    RAW[(X, src)][t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                    for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                    set_lin(cache, st_lin)
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; SM = {}
    with torch.no_grad():
        c0 = fwd(S, 0, P, None)
        for i in qs: LG[i]['qonly'] = rd(c0, mp, SID[i])
        del c0
        nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
        t1 = time.time(); cache, lay, st = stream100(S, int(SIDX[v]), VCc, nsched, nsec, hook=hook); tim['carved'] = round(time.time() - t1, 1)
        del VCc; G = groups_for(nT); nG = len(G)
        mean = lambda T: T.float().view(T.shape[1], nG, GWS, T.shape[-1]).mean(1, keepdim=True).expand(-1, nG, -1, -1).reshape(T.shape).to(T.dtype)
        SEC = {}
        for X in ('A', 'B'):
            for src in SOFT: SEC[(X, src)] = sec_mean({li: torch.cat([RAW[(X, src)][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[(X, src)][t][li][1] for t in range(nT)]) for li in FULL}, G)
            E, BZ = SEC[(X, 'own')]; SEC[(X, 'mean')] = ({li: (mean(K), mean(V_)) for li, (K, V_) in E.items()}, BZ)
        del RAW
        if FIRST[0]:
            SM['armA_lora_B_zero'] = all(bool((t_ == 0).all()) for k_, t_ in ALORA['A'].items() if k_.endswith('.B'))
            MG.GATE['g'].data.zero_(); okz = 0; totz = 0
            try:
                for i in qs[:3]:
                    n0 = rd(cache, mp, SID[i])
                    for key in SEC: okz += int(rd(cache, mp, SID[i], *SEC[key]) == n0); totz += 1
            finally: MG.GATE['g'].data.copy_(G0)
            SM['g0_reads_equal_carved_none'] = f'{okz}/{totz}'; SM['pass'] = bool(SM['armA_lora_B_zero'] and okz == totz); print('CHECK', json.dumps(SM), flush=True)
            if not SM['pass']: sys.exit(3)
            FIRST[0] = False
        PR = {X: [] for X in ('A', 'B')}
        for i in qs:
            LG[i]['carved_none'] = rd(cache, mp, SID[i])
            for X in ('A', 'B'):
                use_arm(X)
                for src in ('own', 'other', 'mean'):
                    if src == 'own': MG.GATE['probe'] = {}
                    LG[i][f'{X}:{src}'] = rd(cache, mp, SID[i], *SEC[(X, src)])
                    if src == 'own': PR[X].append(np.stack([MG.GATE['probe'][li].reshape(MG.HQ, -1, GWS).sum(-1).numpy() for li in FULL])); MG.GATE['probe'] = None
        set_kv(cache, masked_kv(cache, lay))
        for i in qs:
            LG[i]['masked_none'] = rd(cache, mp, SID[i])
            for X in ('A', 'B'):
                use_arm(X); LG[i][f'{X}:masked_own'] = rd(cache, mp, SID[i], *SEC[(X, 'own')]); LG[i][f'{X}:masked_other'] = rd(cache, mp, SID[i], *SEC[(X, 'other')])
    for X in ('A', 'B'):
        np.savez(f'{OD}/{v}.{X}.att.tmp.npz', qids=np.array(qs), grp_own=np.stack(PR[X]).astype(np.float32), tiles=np.array(T30), groups_first=np.array([g[0] for g in G]), groups_last=np.array([g[-1] for g in G]),
                 gates=AGATE[X]['gate.g'].numpy().astype(np.float32), full_layers=np.array(FULL))
        os.replace(f'{OD}/{v}.{X}.att.tmp.npz', f'{OD}/{v}.{X}.att.npz')
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, other=u, nC=nC, nT=nT, G=nG, sec=tim, budget=dict(carved=st['over_base_max']), smoke=SM, arms=args.arms, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right', {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in ('carved_none', 'A:own', 'A:other', 'B:own', 'B:other')}, flush=True)
    del S, cache, SEC; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ckpt', args.ckpt, 'arms', args.arms, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
if not args.smoke: open(f'{OD}/.part{args.part}', 'w').write('done')
