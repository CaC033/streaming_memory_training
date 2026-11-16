"""ovo-130 part b (2026-11-16, lead's change while the jobs were queued): same reads as m130.py without the stream-state write rows (ovo-129
section 4 already measured them), plus a per-video cache of the question-time state so that later full-system evaluations with prefix-state
writes need no video stream.
--mode live : decode + stream the video at the 8K budget with the 512-entry section carved out (no side writes, no LoRA in the stream), save
  results/r130/lvb_cache/<video>.pt, read every question. Cache file = dict(video, other, io (partner segment per own segment), nC, nT, G (merge
  groups), mp (last stream position; question tokens sit at mp+1..), P (prefix length), lay (per full-attention layer: prefix / detail store /
  recent window entry counts), END = {kv: per full-attention layer (keys, values) = prefix + detail store + recent window, lin: DeltaNet states},
  TPOS (system position of each segment's end + 1), kends, tiles, QMP, len_pq, budget, entries, qs, sid (question token ids per id@order),
  meta (task, gt, evidence groups), ref (letter scores of 'detail store alone' r0@o0-3 and 'detail store masked, no section' masked_none@o0-3,
  read live in the same job), gpu, job, node).
  First video of every job: the file is loaded back (m106lib.cache_from logic), the new-LoRA prefix-state section is written again, and
  r0 / gate-0.2 own / masked_none / masked own are re-read for every question x 4 orders and compared bitwise with the live reads.
--mode cached : no decoding, no stream: load the cache file, write the segments from the prompt-prefix state, read. r0 / masked_none are taken
  from the file's ref rows (--reread 1 reads them again and counts bitwise agreement with ref).
Write kinds (--kinds): P = prompt-prefix state at the system positions TPOS[t]..TPOS[t]+9 (ovo-123 W1, verbatim); Q = prompt-prefix state at the
offline slot positions QMP+1+10t.. (the ovo-129 training positions; extra diagnostic). Everything else (LoRAs N = ovo-129, O = ovo-126, projector
B2, merge rule, gate 0.2, shared-softmax diagnostic with the detail store masked, other video pairing, 4 cyclic orders) as m130.py."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r130/lvb'); ap.add_argument('--mode', default='live'); ap.add_argument('--kinds', default='P,Q'); ap.add_argument('--cache', default='results/r130/lvb_cache'); ap.add_argument('--videos', default=''); ap.add_argument('--reread', type=int, default=0); ap.add_argument('--loras', default='N=results/r129/L/final.pt,O=results/r126/L/final.pt'); ap.add_argument('--smoke', type=int, default=0)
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
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
WS = {kv.split('=')[0]: dict(proj='results/r125/B2/final.pt', lora=kv.split('=')[1]) for kv in args.loras.split(',')}; PRJ = {}; LSD = {}
for w, d in WS.items():
    PRJ[w] = load_proj100(f"{B}/{d['proj']}"); PRJ[w].eval(); st_ = torch.load(f"{B}/{d['lora']}", map_location='cpu', weights_only=False); LSD[w] = {k: t.float().to(DEV) for k, t in st_['lora'].items()}; d['step'] = st_.get('step'); d['tensors'] = len(LSD[w])
def use(w): n = LZ.load(LSD[w]); assert n == 24, n
assert bool((MG.GATE['g'] == 0).all()); print('WRITE SIDES', json.dumps(WS), 'gpu', GPU, flush=True); GV = 0.2
def rd(cache, mp, sid, E=None, BZ=None): return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]
def rot(x, k): return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % 4)
# ---- offline prompt-prefix state (pq) and the prefix-state writer: m123.py (ovo-123 W1), verbatim
with torch.no_grad(): cq = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
KVQ = {li: (cq.layers[li].keys.detach().clone(), cq.layers[li].values.detach().clone()) for li in FULL}; STQ = lin_states(cq); NQ = {li: KVQ[li][0].shape[2] for li in FULL}
def resetq(): set_kv(cq, {li: KVQ[li] for li in FULL}); set_lin(cq, STQ)
@torch.no_grad()
def write_pre(soft, pos0):
    resetq(); e = torch.cat([EV[:1], soft, EV[1:]])[None]; p = (pos0 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    with LZ.on(): lm(inputs_embeds=e, position_ids=p, past_key_values=cq, use_cache=True)
    E = {li: (cq.layers[li].keys[:, :, NQ[li]:].clone(), cq.layers[li].values[:, :, NQ[li]:].clone()) for li in FULL}; resetq(); return E
@torch.no_grad()
def write1_m117(soft, j):   # m117.write1(soft, j, lora=True), verbatim logic
    resetq(); e = torch.cat([EV[:1], soft, EV[1:]])[None]; p = (QMP + 1 + GWS * j + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    with LZ.on(): lm(inputs_embeds=e, position_ids=p, past_key_values=cq, use_cache=True)
    E = {li: (cq.layers[li].keys[:, :, NQ[li]:].clone(), cq.layers[li].values[:, :, NQ[li]:].clone()) for li in FULL}; resetq(); return E
WK = tuple(k for k in args.kinds.split(',') if k); assert all(k in ('P', 'Q') for k in WK); CD = f'{B}/{args.cache}'; os.makedirs(CD, exist_ok=True)
if args.videos: vids = [v for v in args.videos.split(',') if v]; assert all(v in VALL for v in vids)
tocpu = lambda x: x.cpu() if torch.is_tensor(x) else x; todev = lambda x: x.to(DEV) if torch.is_tensor(x) else x
def cache_from(state):   # m106lib.cache_from, verbatim logic
    with torch.no_grad(): tm = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    set_kv(tm, {li: (state['kv'][li][0].to(DEV), state['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tm, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in state['lin'].items()}); return tm
@torch.no_grad()
def prefix_sections(z_own, z_oth, TPOS, nT, kinds, loras=None, SM=None):
    """-> {(lora, kind, own/other): (section K/V per layer, zero bias per layer)}, merge groups."""
    G = groups_for(nT); SEC = {}
    for w in (loras or list(WS)):
        use(w); SOFT = {'own': PRJ[w](z_own), 'other': PRJ[w](z_oth)}
        for wr in kinds:
            for s_ in ('own', 'other'):
                RAW = [write_pre(SOFT[s_][t], TPOS[t] if wr == 'P' else QMP + 1 + GWS * t) for t in range(nT)]
                SEC[(w, wr, s_)] = sec_mean({li: torch.cat([RAW[t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[t][li][1] for t in range(nT)]) for li in FULL}, G); del RAW
        if SM is not None:
            mx = 0.0
            for t in [t for t in (0, 7, 30) if t < nT]:
                a_ = write_pre(SOFT['own'][t], QMP + 1 + GWS * t); b_ = write1_m117(SOFT['own'][t], t); mx = max(mx, max(float((a_[li][x_].float() - b_[li][x_].float()).abs().max()) for li in FULL for x_ in (0, 1)))
            SM[f'prefix_writer_offline_slots_vs_m117_write1_maxdiff_{w}'] = mx
    return SEC, G
@torch.no_grad()
def reads(cache, lay, mp, qs, SID, SEC, LG, tim, refs=True):
    """mutates cache (detail store masked for the second half)."""
    t1 = time.time()
    for i in qs:
        for k in range(4):
            if refs: LG[i][f'r0@o{k}'] = rd(cache, mp, SID[(i, k)])
            MG.GATE['g'].data.fill_(GV)
            try:
                for w, wr, s_ in SEC: LG[i][f'g{GV}:{w}:{wr}:{s_}@o{k}'] = rd(cache, mp, SID[(i, k)], *SEC[(w, wr, s_)])
            finally: MG.GATE['g'].data.zero_()
    tim['reads_full'] = round(time.time() - t1, 1); t1 = time.time()
    set_kv(cache, masked_kv(cache, lay))
    for i in qs:
        for k in range(4):
            if refs: LG[i][f'masked_none@o{k}'] = rd(cache, mp, SID[(i, k)])
            for w, wr, s_ in SEC: LG[i][f'masked_{w}:{wr}:{s_}@o{k}'] = rd(cache, mp, SID[(i, k)], SEC[(w, wr, s_)][0], {})
    tim['reads_masked'] = round(time.time() - t1, 1)
def evg(i, sp, G):
    ea, eb = float(QALL[i]['ev_a']), float(QALL[i]['ev_b']); hit = np.where((sp[:, 0] <= eb) & (sp[:, 1] > ea))[0]
    if len(hit) == 0: hit = [int(np.argmin(np.abs(sp.mean(1) - (ea + eb) / 2)))]
    return [g for g, mem in enumerate(G) if set(mem) & set(int(h) for h in hit)]
def vecs(v, u, nT=None, io=None):
    z = np.load(f'{TL}/{v}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; nT = len(T30); Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32)
    io2 = [min(int(t * len(Wu) / nT), len(Wu) - 1) for t in range(nT)]; assert io is None or list(io) == io2
    return torch.from_numpy(z['tile'].astype(np.float32)).to(DEV), torch.from_numpy(Wu[io2]).to(DEV), T30, io2
def out(v, rows, vrow, summ):
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl'); print(v, summ, 'right_o0', {k: sum(int(np.argmax(r['lg'][k + '@o0'])) == r['gt'] for r in rows) for k in ['r0'] + [f'g0.2:{w}:{wr}:{s_}' for w in WS for wr in WK for s_ in ('own', 'other')]}, flush=True)
FIRST = [True]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}; VCc = vision_all(S)
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; z_own, z_oth, T30, io = vecs(v, u); kends = [b - 1 for a, b in T30]; nT = len(kends); sp = np.array(T30, float)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {}; TPOS = [maxpos(S, ke) + 1 for ke in kends]
    if FIRST[0]:
        for w in WS: use(w); cur = LZ.state(); SM[f'lora_swap_maxdiff_{w}'] = max(float((cur[k] - LSD[w][k].cpu()).abs().max()) for k in cur)
    t1 = time.time(); SEC, G = prefix_sections(z_own, z_oth, TPOS, nT, WK, SM=SM if FIRST[0] else None); nG = len(G); tim['prefix_writes'] = round(time.time() - t1, 1)
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]
    with torch.no_grad():
        nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
        t1 = time.time(); cache, lay, st = stream100(S, int(SIDX[v]), VCc, nsched, nsec); tim['stream'] = round(time.time() - t1, 1); del VCc
        END = dict(kv={li: (cache.layers[li].keys.cpu(), cache.layers[li].values.cpu()) for li in FULL}, lin={i: (r.cpu(), cv.cpu()) for i, (r, cv) in lin_states(cache).items()})
        entries = [int(cache.layers[li].keys.shape[2]) for li in FULL]; layd = [{k_: lay[j][k_] for k_ in ('P', 'old', 'rec')} for j in range(len(FULL))]
        EV_G = {i: evg(i, sp, G) for i in qs}; SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
        if FIRST[0]:
            ok = tot = 0
            if SEC:
                k0 = list(SEC)[0]; Ez = {li: (SEC[k0][0][li][0][:, :, :0], SEC[k0][0][li][1][:, :, :0]) for li in FULL}
                for i in qs[:3]:
                    for k in range(4): ok += int(rd(cache, mp, SID[(i, k)], Ez, {}) == rd(cache, mp, SID[(i, k)])); tot += 1
            SM['empty_section_equals_r0'] = f'{ok}/{tot}'; SM['pass'] = bool(ok == tot and max([0.0] + [v_ for k_, v_ in SM.items() if k_.startswith('lora_swap') or k_.startswith('prefix_writer')]) == 0.0); print('CHECK', json.dumps(SM), flush=True)
        reads(cache, lay, mp, qs, SID, SEC, LG, tim)
    d = dict(video=v, other=u, io=io, nC=nC, nT=nT, G=G, mp=mp, P=P, lay=layd, END=END, TPOS=TPOS, kends=kends, tiles=T30, QMP=QMP, len_pq=len(pq), budget=dict(MBUD=MBUD, carved=st['over_base_max']), entries=entries, qs=qs,
             sid={f'{i}@o{k}': tocpu(SID[(i, k)]) for i in qs for k in range(4)}, meta={i: dict(task=QALL[i]['task'], gt=QALL[i]['gt'], ev_groups=EV_G[i]) for i in qs},
             ref={i: {k_: s_ for k_, s_ in LG[i].items() if k_.startswith('r0@') or k_.startswith('masked_none@')} for i in qs}, gpu=GPU, job=JOB, node=NODE)
    path = f'{CD}/{v}.pt'; t1 = time.time(); torch.save(d, path + '.tmp'); os.replace(path + '.tmp', path); tim['save'] = round(time.time() - t1, 1); mb = round(os.path.getsize(path) / 1e6, 1); del d, END
    if FIRST[0]:   # load the file back and re-read everything that later evaluations will read from it
        del cache; t1 = time.time(); d2 = torch.load(path, map_location='cpu', weights_only=False); c2 = cache_from(d2['END']); SEC2, _ = prefix_sections(z_own, z_oth, d2['TPOS'], d2['nT'], ['P'] if 'P' in WK else [], loras=['N']) if 'N' in WS else ({}, None)
        SID2 = {(i, k): todev(d2['sid'][f'{i}@o{k}']) for i in qs for k in range(4)}; LG2 = {i: {} for i in qs}; reads(c2, d2['lay'], d2['mp'], qs, SID2, SEC2, LG2, {})
        for nm in sorted(set(k_.split('@')[0] for k_ in LG2[qs[0]])): SM[f'cache_reread_equal:{nm}'] = f"{sum(int(LG2[i][f'{nm}@o{k}'] == LG[i][f'{nm}@o{k}']) for i in qs for k in range(4))}/{4 * len(qs)}"
        SM['cache_pass'] = all(v_.split('/')[0] == v_.split('/')[1] for k_, v_ in SM.items() if k_.startswith('cache_reread')); tim['cache_reread'] = round(time.time() - t1, 1); print('CHECK2', json.dumps(SM), flush=True); del c2, d2, SEC2; FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, ev_groups=EV_G[i], lg=LG[i]) for i in qs]
    vrow = dict(kind='video', mode='live', video=v, other=u, nC=nC, nT=nT, G=nG, P=P, mp=mp, TPOS_first_last=[TPOS[0], TPOS[-1]], QMP=QMP, len_pq=len(pq), offline_slot_first_last=[QMP + 1, QMP + GWS * nT], sec=tim, budget=dict(carved=st['over_base_max']), smoke=SM, write_sides=WS, kinds=list(WK), gate=GV,
                lay=layd, entries=entries, cache_mb=mb, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    out(v, rows, vrow, f"chunks {nC} q {len(qs)} sec {tim} cache_mb {mb} total {round(time.time() - t0, 1)}")
    del S, SEC; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
def one_cached(v):
    t0 = time.time(); tim = {}; d = torch.load(f'{CD}/{v}.pt', map_location='cpu', weights_only=False); cache = cache_from(d['END']); tim['load'] = round(time.time() - t0, 1); nT = d['nT']; mp = d['mp']
    z_own, z_oth, T30, io = vecs(v, d['other'], io=d['io']); assert T30 == [tuple(x) for x in d['tiles']] and len(T30) == nT
    qs = d['qs'][:args.smoke] if args.smoke else d['qs']; LG = {i: ({} if args.reread else dict(d['ref'][i])) for i in qs}; SM = {}
    t1 = time.time(); SEC, G = prefix_sections(z_own, z_oth, d['TPOS'], nT, WK, SM=SM if FIRST[0] else None); assert G == d['G']; tim['prefix_writes'] = round(time.time() - t1, 1)
    SID = {(i, k): todev(d['sid'][f'{i}@o{k}']) for i in qs for k in range(4)}; reads(cache, d['lay'], mp, qs, SID, SEC, LG, tim, refs=bool(args.reread))
    if args.reread: SM['ref_reread_equal'] = f"{sum(int(LG[i][k_] == d['ref'][i][k_]) for i in qs for k_ in d['ref'][i])}/{sum(len(d['ref'][i]) for i in qs)}"
    if SM: print('CHECK', json.dumps(SM), flush=True)
    FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=d['meta'][i]['task'], gt=d['meta'][i]['gt'], nC=d['nC'], ev_groups=d['meta'][i]['ev_groups'], lg=LG[i]) for i in qs]
    vrow = dict(kind='video', mode='cached', video=v, other=d['other'], nC=d['nC'], nT=nT, G=len(G), P=d['P'], mp=mp, TPOS_first_last=[d['TPOS'][0], d['TPOS'][-1]], QMP=QMP, len_pq=len(pq), offline_slot_first_last=[QMP + 1, QMP + GWS * nT], sec=tim, budget=d['budget'], smoke=SM, write_sides=WS, kinds=list(WK), gate=GV,
                lay=d['lay'], entries=d['entries'], cache_job=d['job'], cache_gpu=d['gpu'], gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    out(v, rows, vrow, f"cached q {len(qs)} sec {tim} total {round(time.time() - t0, 1)}")
    del cache, SEC, d; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, 'mode', args.mode, 'kinds', WK, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): (one if args.mode == 'live' else one_cached)(v)
print('ALL_DONE130', flush=True); sys.stdout.flush(); os._exit(0)
