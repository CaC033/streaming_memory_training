"""ovo-134 (2026-11-17): where the full-system segment gain comes from, write side B (ovo-125 B2 projector + ovo-126 K/V LoRA 'O'), full system
(8K detail store + segment section merged to <= 51 groups, separate softmax over the section x fixed gate 0.2), every segment written independently
from the prompt-prefix state at its stream position TPOS[t]..TPOS[t]+9 (m130b.py write_pre / kind 'P', verbatim), 4 cyclic option orders.
Reads per question x order: r0 (detail store alone; re-read, compared with the cache ref and ovo-130), own (re-read, compared with ovo-130
g0.2:O:P:own), and the new readings
  far      : own segments, each evidence segment t (30-s tiles overlapping [ev_a, ev_b], m130b.evg rule) gets the WeMM vector of the own segment
             farthest from t in time (|t - s| in tile index, ties -> smaller s) among segments outside the evidence span, written at TPOS[t];
             merged as usual. Questions whose evidence groups cover all groups: no far read (counted).
  shuffle  : own WeMM vectors permuted across slots, perm = RandomState(134000 + index of the video in qsel51).permutation(nT), written at TPOS[t].
  black    : every slot = WeMM vector of a 30-s all-black clip (results/r134/black.npz, key = the video's frame size; cast to fp16 like the tiles),
             LoRA on, written at TPOS[t].
  lora_off : own segments written with the K/V LoRA disabled (projector B2 on).
--mode cached: question-time state from results/r130/lvb_cache/<video>.pt (m130b format). --mode live: stream the video as m130b.one (8K budget,
512-entry section carved out, no side writes), save results/r134/lvb_cache/<video>.pt in the same format (ref = r0 read live), then read it back
through the cached path (r0 re-read vs live ref = cache check).
Output results/r134/lvb/<video>.jsonl (resume: videos with an output file are skipped)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--outdir', default='results/r134/lvb'); ap.add_argument('--mode', default='cached'); ap.add_argument('--videos', default='')
ap.add_argument('--c130', default='results/r130/lvb_cache'); ap.add_argument('--c134', default='results/r134/lvb_cache'); ap.add_argument('--lora', default='results/r126/L/final.pt'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m111g as MG
import m90lib as _m9
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); TL = f'{B}/results/r101/r83v/v'; GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
vids = [v for v in args.videos.split(',') if v]; assert vids and all(v in VALL for v in vids)
PRJ = load_proj100(f'{B}/results/r125/B2/final.pt'); PRJ.eval(); st_ = torch.load(f'{B}/{args.lora}', map_location='cpu', weights_only=False); LSD = {k: t.float().to(DEV) for k, t in st_['lora'].items()}
n_ = LZ.load(LSD); assert n_ == 24, n_; cur = LZ.state(); LORA_SWAP = max(float((cur[k] - LSD[k].cpu()).abs().max()) for k in cur); del cur
BLK = dict(np.load(f'{B}/results/r134/black.npz')); BKEY = json.load(open(f'{B}/results/r134/black.json'))['video_key']
O130 = {}
assert bool((MG.GATE['g'] == 0).all()); GV = 0.2; print('write side B2 +', args.lora, 'lora step', st_.get('step'), 'gpu', GPU, flush=True)
def rd(cache, mp, sid, E=None, BZ=None): return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]
def rot(x, k): return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % 4)
with torch.no_grad(): cq = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
KVQ = {li: (cq.layers[li].keys.detach().clone(), cq.layers[li].values.detach().clone()) for li in FULL}; STQ = lin_states(cq); NQ = {li: KVQ[li][0].shape[2] for li in FULL}
def resetq(): set_kv(cq, {li: KVQ[li] for li in FULL}); set_lin(cq, STQ)
@torch.no_grad()
def write_pre(soft, pos0, lora=True):   # m130b.write_pre verbatim; lora=False -> same forward without the LoRA
    resetq(); e = torch.cat([EV[:1], soft, EV[1:]])[None]; p = (pos0 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    if lora:
        with LZ.on(): lm(inputs_embeds=e, position_ids=p, past_key_values=cq, use_cache=True)
    else: lm(inputs_embeds=e, position_ids=p, past_key_values=cq, use_cache=True)
    E = {li: (cq.layers[li].keys[:, :, NQ[li]:].clone(), cq.layers[li].values[:, :, NQ[li]:].clone()) for li in FULL}; resetq(); return E
def mk(RAW, G): return sec_mean({li: torch.cat([r[li][0] for r in RAW]) for li in FULL}, {li: torch.cat([r[li][1] for r in RAW]) for li in FULL}, G)
tocpu = lambda x: x.cpu() if torch.is_tensor(x) else x; todev = lambda x: x.to(DEV) if torch.is_tensor(x) else x
def cache_from(state):   # m130b.cache_from verbatim
    with torch.no_grad(): tm = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    set_kv(tm, {li: (state['kv'][li][0].to(DEV), state['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tm, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in state['lin'].items()}); return tm
def hits(i, sp):   # m130b.evg segment rule
    ea, eb = float(QALL[i]['ev_a']), float(QALL[i]['ev_b']); hit = np.where((sp[:, 0] <= eb) & (sp[:, 1] > ea))[0]
    if len(hit) == 0: hit = [int(np.argmin(np.abs(sp.mean(1) - (ea + eb) / 2)))]
    return sorted(int(h) for h in hit)
def evg(i, sp, G): H = set(hits(i, sp)); return [g for g, mem in enumerate(G) if set(mem) & H]
def vecs(v, u, io=None):   # m130b.vecs verbatim
    z = np.load(f'{TL}/{v}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; nT = len(T30); Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32)
    io2 = [min(int(t * len(Wu) / nT), len(Wu) - 1) for t in range(nT)]; assert io is None or list(io) == io2
    return torch.from_numpy(z['tile'].astype(np.float32)).to(DEV), torch.from_numpy(Wu[io2]).to(DEV), T30, io2
def live_cache(v):   # m130b.one, stream part verbatim (no sections); ref = r0 read live
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); VCc = vision_all(S)
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; z_own, z_oth, T30, io = vecs(v, u); kends = [b - 1 for a, b in T30]; nT = len(kends); sp = np.array(T30, float)
    qs = qof(v); TPOS = [maxpos(S, ke) + 1 for ke in kends]; G = groups_for(nT); nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]
    with torch.no_grad():
        nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS); t1 = time.time(); cache, lay, st = stream100(S, int(SIDX[v]), VCc, nsched, nsec); ts = round(time.time() - t1, 1); del VCc
        END = dict(kv={li: (cache.layers[li].keys.cpu(), cache.layers[li].values.cpu()) for li in FULL}, lin={i: (r.cpu(), cv.cpu()) for i, (r, cv) in lin_states(cache).items()})
        entries = [int(cache.layers[li].keys.shape[2]) for li in FULL]; layd = [{k_: lay[j][k_] for k_ in ('P', 'old', 'rec')} for j in range(len(FULL))]
        EV_G = {i: evg(i, sp, G) for i in qs}; SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
        REF = {i: {f'r0@o{k}': rd(cache, mp, SID[(i, k)]) for k in range(4)} for i in qs}
    d = dict(video=v, other=u, io=io, nC=nC, nT=nT, G=G, mp=mp, P=P, lay=layd, END=END, TPOS=TPOS, kends=kends, tiles=T30, QMP=QMP, len_pq=len(pq), budget=dict(MBUD=MBUD, carved=st['over_base_max']), entries=entries, qs=qs,
             sid={f'{i}@o{k}': tocpu(SID[(i, k)]) for i in qs for k in range(4)}, meta={i: dict(task=QALL[i]['task'], gt=QALL[i]['gt'], ev_groups=EV_G[i]) for i in qs}, ref=REF, gpu=GPU, job=JOB, node=NODE)
    CD = f'{B}/{args.c134}'; os.makedirs(CD, exist_ok=True); path = f'{CD}/{v}.pt'; torch.save(d, path + '.tmp'); os.replace(path + '.tmp', path)
    del d, END, cache, S; torch.cuda.empty_cache(); return dict(stream=ts, live_total=round(time.time() - t0, 1))
FIRST = [True]
def one_cached(v, path, extra):
    t0 = time.time(); tim = dict(extra); d = torch.load(path, map_location='cpu', weights_only=False); cache = cache_from(d['END']); tim['load'] = round(time.time() - t0, 1); nT = d['nT']; mp = d['mp']; TPOS = d['TPOS']
    z_own, _, T30, io = vecs(v, d['other'], io=d['io']); assert T30 == [tuple(x) for x in d['tiles']] and len(T30) == nT; sp = np.array(T30, float)
    G = groups_for(nT); assert G == d['G']; qs = d['qs'][:args.smoke] if args.smoke else d['qs']; SM = {}
    for i in qs: assert evg(i, sp, G) == d['meta'][i]['ev_groups'], i
    t1 = time.time()
    with torch.no_grad():
        SO = PRJ(z_own); RAW = [write_pre(SO[t], TPOS[t]) for t in range(nT)]; SEC = {'own': mk(RAW, G)}
        perm = np.random.RandomState(134000 + VALL.index(v)).permutation(nT); SEC['shuffle'] = mk([write_pre(SO[int(perm[t])], TPOS[t]) for t in range(nT)], G)
        zb = torch.from_numpy(BLK[BKEY[v]].astype(np.float16).astype(np.float32)).to(DEV)[None]; SBk = PRJ(zb)[0]; SEC['black'] = mk([write_pre(SBk, TPOS[t]) for t in range(nT)], G)
        RLO = [write_pre(SO[t], TPOS[t], lora=False) for t in range(nT)]; SEC['lora_off'] = mk(RLO, G)
        SM['lora_off_vs_own_write_maxdiff'] = max(float((RLO[t][li][x_].float() - RAW[t][li][x_].float()).abs().max()) for t in (0, nT - 1) for li in FULL for x_ in (0, 1)); del RLO
        FAR = {}; FSEC = {}; nall = 0; farchk = [0, 0]
        for i in qs:
            if len(d['meta'][i]['ev_groups']) == len(G): nall += 1; continue
            H = hits(i, sp); out_ = [s for s in range(nT) if s not in H]; fm = {t: max(out_, key=lambda s: (abs(s - t), -s)) for t in H}; FAR[i] = dict(hits=H, far={str(t): s for t, s in fm.items()})
            key = tuple(sorted(fm.items()))
            if key not in FSEC:
                R2 = list(RAW)
                for t, s in fm.items(): R2[t] = write_pre(SO[s], TPOS[t])
                FSEC[key] = mk(R2, G); del R2
                if len(FSEC) <= 3:   # groups without a replaced segment must equal own bitwise
                    keep = [g for g, mem in enumerate(G) if not set(mem) & set(fm)]
                    for li in FULL:
                        for x_ in (0, 1):
                            A_ = FSEC[key][0][li][x_].view(1, -1, len(G), GWS, FSEC[key][0][li][x_].shape[-1]); B_ = SEC['own'][0][li][x_].view(1, -1, len(G), GWS, A_.shape[-1])
                            farchk[0] += int(torch.equal(A_[:, :, keep], B_[:, :, keep])); farchk[1] += 1
            FAR[i]['key'] = key
        SM['far_nonevidence_groups_equal_own'] = f'{farchk[0]}/{farchk[1]}'; SM['far_skipped_all_groups'] = nall; SM['far_distinct_sections'] = len(FSEC)
    tim['writes'] = round(time.time() - t1, 1)
    SID = {(i, k): todev(d['sid'][f'{i}@o{k}']) for i in qs for k in range(4)}; LG = {i: {} for i in qs}; t1 = time.time()
    with torch.no_grad():
        if FIRST[0]:
            Ez = {li: (SEC['own'][0][li][0][:, :, :0], SEC['own'][0][li][1][:, :, :0]) for li in FULL}; ok = tot = 0
            for i in qs[:3]:
                for k in range(4): ok += int(rd(cache, mp, SID[(i, k)], Ez, {}) == rd(cache, mp, SID[(i, k)])); tot += 1
            SM['empty_section_equals_r0'] = f'{ok}/{tot}'; SM['lora_swap_maxdiff'] = LORA_SWAP
        for i in qs:
            for k in range(4):
                LG[i][f'r0@o{k}'] = rd(cache, mp, SID[(i, k)]); MG.GATE['g'].data.fill_(GV)
                try:
                    for nm in ('own', 'shuffle', 'black', 'lora_off'): LG[i][f'{nm}@o{k}'] = rd(cache, mp, SID[(i, k)], *SEC[nm])
                    if i in FAR: LG[i][f'far@o{k}'] = rd(cache, mp, SID[(i, k)], *FSEC[FAR[i]['key']])
                finally: MG.GATE['g'].data.zero_()
    tim['reads'] = round(time.time() - t1, 1)
    o130 = {x['id']: x for x in map(json.loads, open(f'{B}/results/r130/lvb/{v}.jsonl')) if x.get('kind') == 'q'}
    SM['own_equal_ovo130'] = f"{sum(int(LG[i][f'own@o{k}'] == o130[i]['lg'][f'g0.2:O:P:own@o{k}']) for i in qs for k in range(4))}/{4 * len(qs)}"
    SM['own_argmax_equal_ovo130'] = f"{sum(int(np.argmax(LG[i][f'own@o{k}']) == np.argmax(o130[i]['lg'][f'g0.2:O:P:own@o{k}'])) for i in qs for k in range(4))}/{4 * len(qs)}"
    SM['own_maxdiff_ovo130'] = max(max(abs(a - b) for a, b in zip(LG[i][f'own@o{k}'], o130[i]['lg'][f'g0.2:O:P:own@o{k}'])) for i in qs for k in range(4))
    SM['r0_equal_ovo130'] = f"{sum(int(LG[i][f'r0@o{k}'] == o130[i]['lg'][f'r0@o{k}']) for i in qs for k in range(4))}/{4 * len(qs)}"
    SM['r0_equal_cache_ref'] = f"{sum(int(LG[i][f'r0@o{k}'] == d['ref'][i][f'r0@o{k}']) for i in qs for k in range(4))}/{4 * len(qs)}"
    print('CHECK', v, json.dumps(SM), flush=True); FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=d['meta'][i]['task'], gt=d['meta'][i]['gt'], nC=d['nC'], ev_groups=d['meta'][i]['ev_groups'], far=({k_: v_ for k_, v_ in FAR[i].items() if k_ != 'key'} if i in FAR else None), lg=LG[i]) for i in qs]
    vrow = dict(kind='video', mode=args.mode, cache=path, video=v, nC=d['nC'], nT=nT, G=len(G), perm=[int(x) for x in perm], black_key=BKEY[v], TPOS_first_last=[TPOS[0], TPOS[-1]], sec=tim, checks=SM, gate=GV,
                cache_job=d['job'], gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'q', len(qs), 'sec', tim, 'right_o0', {nm: sum(int(np.argmax(r['lg'][nm + '@o0'])) == r['gt'] for r in rows if nm + '@o0' in r['lg']) for nm in ('r0', 'own', 'far', 'shuffle', 'black', 'lora_off')}, flush=True)
    del cache, SEC, FSEC, RAW, d; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, 'mode', args.mode, flush=True)
for v in vids:
    if os.path.exists(f'{OD}/{v}.jsonl'): continue
    if args.mode == 'live':
        p = f'{B}/{args.c134}/{v}.pt'; ex = live_cache(v) if not os.path.exists(p) else {}; one_cached(v, p, ex)
    else: one_cached(v, f'{B}/{args.c130}/{v}.pt', {})
print('ALL_DONE134', flush=True); sys.stdout.flush(); os._exit(0)
