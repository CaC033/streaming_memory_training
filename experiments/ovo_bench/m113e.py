"""ovo-113 LVBench part (2026-11-14, user-approved; round-19 cards 2, 5, 3; no training) = m111e.py's stream, writes and reads (ovo-111
step-150 gates, LoRA and projector; section merged to at most 51 groups; question at the stream end) with these reads in one job per video:
 carved_none, own / other / mean (ovo-111 projector; other = next video's 30-s vectors cycled to the same count; mean = per-position mean
   over the final groups of K and V); card 2: own_or / other_or / mean_or, own_rg / other_rg / mean_rg (m113lib.map_soft written by the same
   side forward); card 5: own_c5 / other_c5 / mean_c5 (values minus their group mean); card 3 step 2: c3own_<tau> / c3oth_<tau> /
   c3shuf_<tau> (group weights = softmax(raw cos(option, group) / tau), group address = mean of its 30-s WeMM vectors); masked_none /
   masked_own / masked_other and card 3 step 1 masked_evown / masked_evoth (detail store masked, only the evidence groups: groups holding a
   30-s segment that overlaps the LVBench evidence time, else the nearest, as an111a.py); qonly. The no-carve 'base' stream of m111e is not run.
 Stored per question: lf_* = per option max raw cosine over the 30-s segments (own / other) and over the merged groups (late fusion arm).
Smoke checks on the first video of each job: card 2 generic path (a duplicate 'own_chk' write with the ovo-111 projector) = own, bitwise;
card 5 identical groups -> values 0 and reads = carved_none, bitwise; card 3 uniform / tau -> 0 checks as m113v.py."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--ckpt', default='results/r111/train/val_step150.pt'); ap.add_argument('--outdir', default='results/r113/lvb'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--lora_rand', type=float, default=0.0); ap.add_argument('--cmp', default=''); ap.add_argument('--gate_rand', type=float, default=0.0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m111g as MG
import m113lib as X3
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

TAUS = [0.005, 0.01, 0.02, 0.04]; X3.load_map()
QEV = {x['id']: (float(x['ev_a']), float(x['ev_b'])) for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl')) if x.get('ev_a') is not None and x.get('ev_b') is not None}
FIRST = [True]
def rdw(cache, mp, sid, SE=None, W=None):
    X3.C3['W'] = W
    try: return rd(cache, mp, sid, *SE) if SE is not None else rd(cache, mp, sid)
    finally: X3.C3['W'] = None
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}; VCc = vision_all(S)
    z = np.load(f'{TL}/{v}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; kends = [b - 1 for a, b in T30]; nT = len(kends)
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; zu = np.load(f'{TL}/{u}.npz'); Wx = zu['tile'].astype(np.float32)[np.arange(nT) % len(zu['tile'])]
    Wo = z['tile'].astype(np.float32); smoke = FIRST[0]
    with torch.no_grad():
        Wo_t = torch.from_numpy(Wo).to(DEV); Wx_t = torch.from_numpy(Wx).to(DEV)
        SOFT = {'own': proj(Wo_t), 'other': proj(Wx_t), 'own_or': X3.map_soft(Wo_t, 'or'), 'other_or': X3.map_soft(Wx_t, 'or'), 'own_rg': X3.map_soft(Wo_t, 'rg'), 'other_rg': X3.map_soft(Wx_t, 'rg')}
        if smoke: SOFT['own_chk'] = proj(Wo_t)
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
        nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
        t1 = time.time(); cache, lay, st = stream100(S, int(SIDX[v]), VCc, nsched, nsec, hook=hook); tim['carved'] = round(time.time() - t1, 1)
        del VCc; G = groups_for(nT); nG = len(G)
        SEC = {k: sec_mean({li: torch.cat([RAW[k][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[k][t][li][1] for t in range(nT)]) for li in FULL}, G) for k in SOFT}
        del RAW
        for a in ('', '_or', '_rg'): SEC['mean' + a] = X3.mean_sec(SEC['own' + a], nG)
        for k in ('own', 'other', 'mean'): SEC[k + '_c5'] = X3.sub_mean(SEC[k], nG)
        GVo = np.stack([Wo[g].mean(0) for g in G]); GVx = np.stack([Wx[g].mean(0) for g in G]); perm = np.random.default_rng(int(SIDX[v]) + 3).permutation(nG)
        zq = {int(q): j for j, q in enumerate(z['qids'])}; tl = np.array(T30); LAB = {}; SIM = {}; EVG = {}; LF = {}
        for i in qs:
            O = z['tqo'][zq[i]].astype(np.float32); assert len(O) == len(QALL[i]['options']) == 4
            LAB[i] = X3.opt_labels(SID[i].tolist(), 4); So = X3.cosm(O, GVo); Sx = X3.cosm(O, GVx); SIM[i] = (So, Sx, So[:, perm])
            ea, eb = QEV[i]; hit = (tl[:, 0] <= eb) & (tl[:, 1] > ea)
            if not hit.any(): hit = np.zeros(len(tl), bool); hit[int(np.argmin(np.abs(tl.mean(1) - (ea + eb) / 2)))] = True
            EVG[i] = [g for g in range(nG) if hit[G[g]].any()]
            LF[i] = dict(own30=[round(float(x), 5) for x in X3.cosm(O, Wo).max(1)], oth30=[round(float(x), 5) for x in X3.cosm(O, Wx).max(1)], owng=[round(float(x), 5) for x in So.max(1)], othg=[round(float(x), 5) for x in Sx.max(1)])
        if smoke:
            q3 = qs[:3]
            SS = X3.same_groups(SEC['own'], nG, 0); S5 = X3.sub_mean(SS, nG); SM['c5_identical_values_zero'] = all(bool((S5[0][li][1] == 0).all()) for li in FULL)
            SM['c5_identical_reads_equal_none'] = f"{sum(int(rdw(cache, mp, SID[i], S5) == rdw(cache, mp, SID[i])) for i in q3)}/{len(q3)}"
            d1 = []; d2 = []; am = 0
            for i in q3:
                lab = LAB[i]; a = rdw(cache, mp, SID[i], SS, X3.c3_weights(np.zeros((4, nG)), 0.01, lab)); b = rdw(cache, mp, SID[i], SS); d1.append(max(abs(x - y) for x, y in zip(a, b)))
                row = np.linspace(0.0, 0.1, nG)[np.random.default_rng(0).permutation(nG)]; gs = int(np.argmax(row))
                a = rdw(cache, mp, SID[i], SEC['own'], X3.c3_weights(np.tile(row, (4, 1)), 1e-6, lab)); b = rdw(cache, mp, SID[i], X3.pick_groups(SEC['own'], nG, [gs])); d2.append(max(abs(x - y) for x, y in zip(a, b))); am += int(np.argmax(a) == np.argmax(b))
            SM['c3_uniform_vs_identical_maxdiff'] = max(d1); SM['c3_tau0_vs_single_group_maxdiff'] = max(d2); SM['c3_tau0_same_argmax'] = f'{am}/{len(q3)}'
            SM['soft_rms'] = {k: round(float(x.float().pow(2).mean().sqrt()), 5) for k, x in SOFT.items()}
        for i in qs:
            L_ = LG[i]; So, Sx, Ss = SIM[i]; lab = LAB[i]
            L_['carved_none'] = rdw(cache, mp, SID[i])
            for k, SE in SEC.items(): L_[k] = rdw(cache, mp, SID[i], SE)
            for tau in TAUS:
                L_[f'c3own_{tau}'] = rdw(cache, mp, SID[i], SEC['own'], X3.c3_weights(So, tau, lab)); L_[f'c3oth_{tau}'] = rdw(cache, mp, SID[i], SEC['other'], X3.c3_weights(Sx, tau, lab))
                L_[f'c3shuf_{tau}'] = rdw(cache, mp, SID[i], SEC['own'], X3.c3_weights(Ss, tau, lab))
        set_kv(cache, masked_kv(cache, lay))
        for i in qs:
            L_ = LG[i]; L_['masked_none'] = rdw(cache, mp, SID[i]); L_['masked_own'] = rdw(cache, mp, SID[i], SEC['own']); L_['masked_other'] = rdw(cache, mp, SID[i], SEC['other'])
            L_['masked_evown'] = rdw(cache, mp, SID[i], X3.pick_groups(SEC['own'], nG, EVG[i])); L_['masked_evoth'] = rdw(cache, mp, SID[i], X3.pick_groups(SEC['other'], nG, EVG[i]))
    if smoke:
        SM['c2_generic_reads_bitwise'] = f"{sum(int(LG[i]['own_chk'] == LG[i]['own']) for i in qs)}/{len(qs)}"
        SM['pass'] = bool(SM['c2_generic_reads_bitwise'] == f'{len(qs)}/{len(qs)}' and SM['c5_identical_values_zero'] and SM['c5_identical_reads_equal_none'] == f'{len(q3)}/{len(q3)}'
                          and SM['c3_uniform_vs_identical_maxdiff'] <= 0.25 and SM['c3_tau0_vs_single_group_maxdiff'] <= 0.125 and am == len(q3))
        print('CHECK', json.dumps(SM), flush=True)
        if not SM['pass']: sys.exit(3)
        FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, evg=EVG[i], lf=LF[i], lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, other=u, nC=nC, nT=nT, G=nG, groups=[list(map(int, g)) for g in G], perm=[int(x) for x in perm], sec=tim, budget=dict(carved=st['over_base_max']), smoke=SM, gates=GATES, taus=TAUS,
                gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right', {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in ('carved_none', 'own', 'other', 'own_or', 'own_rg', 'own_c5')}, flush=True)
    del S, cache, SEC; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ckpt', args.ckpt, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
if not args.smoke: open(f'{OD}/.part{args.part}', 'w').write('done')
