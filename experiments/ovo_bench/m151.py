"""ovo-151 (2026-11-19, no training): segment-side ablations of the open-source write side on full LVBench (103 videos, 1,549 q), one stream per
video. Code = m149.py (ovo-149) with only: several write sides, each with its own projector and LoRA (--sides tag=projector|lora, lora 'none' = the
ovo-145 LoRA with B set to 0, i.e. projector only), and several constant gates per write side (--gates tag=g1:g2). Write sides:
  X = T002 projector + ovo-145 LoRA (open-source version; gates 0.1 / 0.2 / 0.4)
  P = T002 projector, no LoRA (stage 1 only; gate 0.2)
  O = ovo-125 B2 projector + ovo-126 LoRA (old B; gate 0.2)
Each with own / other-video segments, prompt-prefix-state writes, separate softmax x gate, <= 51 groups. r0 = detail store alone (same stream).
Keys 'g{gate}:{tag}:P:{own|other}@o{k}'. m149 docstring follows."""
"""ovo-149 (2026-11-18, no training): full LVBench (103 videos, 1,549 q) in the full 2B system with the ovo-145 write side (T002 projector
results/r135/returns/T002/stage1/final.pt + LoRA results/r145/L/final.pt). Code = m130.py (ovo-130) with: all 103 videos of data/lvb_full_stream.jsonl
(sorted; 'other' = next video in that order, segment t <- partner floor(t*n_partner/n_own)); only the prompt-prefix-state write P (S, Q and the masked reads
dropped); WeMM 30-s tiles from results/r101/r83v/v when present, else results/r149/tiles (m149w.py, same encoder settings). Reads per question, 4 cyclic
option orders: r0 = detail store alone; g0.2:X:P:own / other. Main score = original order (o0). m130 docstring follows."""
"""ovo-130 (2026-11-16, no training): the full system on LVBench with the segments written from the prompt-prefix state (the way the
ovo-129 LoRA was trained) instead of the stream state. Code = m129f.py (ovo-129 section 4, itself m127.py) plus ovo-123's prefix-state writer
(m123.py write_pre, its 'W1' path). LVBench 314, detail store 8K, segment section 512 entries / layer merged to <= 51 groups by the system rule
(m104lib.groups_for + sec_mean), projector results/r125/B2/final.pt for every row, K/V LoRA active only while a segment's 10 entries
(<|vision_start|> + 8 soft tokens + <|vision_end|>) are written. LoRAs (--loras): N = ovo-129 (results/r129/L/final.pt), O = ovo-126.
Write kinds (all rows of a video in the same job; the stream itself never runs with a LoRA on):
  S = stream state: side forward from the current stream cache at the end of segment t (prefix + detail store + recent window + DeltaNet state
      of the stream so far), position ids TPOS[t] .. TPOS[t]+9, TPOS[t] = maxpos(stream, last 1-s chunk of segment t) + 1; cut out right after.
  P = prompt-prefix state: each segment written separately from the offline prompt-prefix cache (pq, 15 tokens: full-attention K/V and DeltaNet
      state of pq only, no video content), position ids TPOS[t] .. TPOS[t]+9 = the same system positions as S (ovo-123 W1, verbatim).
  Q = prompt-prefix state at the OFFLINE slot positions QMP+1+10t .. QMP+10+10t (the positions used in the ovo-129 / ovo-118 training; extra
      diagnostic, not part of the pre-stated reading; videos have 61-142 segments, training saw slots 0-50 only).
In every case the stored keys carry the rotary position at which they were written (the cache stores keys after the rotary embedding); merging
takes the plain mean of the member segments' K and V; the question tokens sit at mp+1.. with mp = maxpos(stream end).
Reads per question, one at a time, 4 cyclic option orders: r0 = detail store alone; g0.2:<LoRA>:<write>:own / other = + section through the
separate softmax x constant gate 0.2 (m111g); masked_none, masked_<LoRA>:<write>:own / other = detail store masked (prefix + recent window),
section in the ordinary single softmax (diagnostic). Other video = next video of data/qsel51.json, segment t <- partner segment
floor(t * n_partner / n_own), written the same way at the same positions.
Checks (first video of every job): section of length 0 -> read equals r0 bitwise; LoRA tensors after a swap equal the file's; the prefix writer
at the offline slots equals the m117 write1 logic bitwise (3 segments)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r151/lvb'); ap.add_argument('--sides', default='X=results/r135/returns/T002/stage1/final.pt|results/r145/L/final.pt,P=results/r135/returns/T002/stage1/final.pt|none,O=results/r125/B2/final.pt|results/r126/L/final.pt'); ap.add_argument('--gates', default='X=0.1:0.2:0.4,P=0.2,O=0.2'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m111g as MG
import m90lib as _m9
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); TL = f'{B}/results/r101/r83v/v'; TL2 = f'{B}/results/r149/tiles'; tlp = lambda v: f'{TL}/{v}.npz' if os.path.exists(f'{TL}/{v}.npz') else f'{TL2}/{v}.npz'; GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL}); SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
HASW = lambda v: os.path.exists(tlp(v)) and os.path.exists(tlp(VALL[(VALL.index(v) + 1) % len(VALL)]))
vids = [sorted([v for v in VALL if HASW(v)], key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
WS = {kv.split('=')[0]: dict(proj=kv.split('=')[1].split('|')[0], lora=kv.split('=')[1].split('|')[1]) for kv in args.sides.split(',')}; PRJ = {}; LSD = {}
GATES = {kv.split('=')[0]: [float(g) for g in kv.split('=')[1].split(':')] for kv in args.gates.split(',')}
for w, d in WS.items():
    PRJ[w] = load_proj100(f"{B}/{d['proj']}"); PRJ[w].eval(); st_ = torch.load(f"{B}/{d['lora'] if d['lora'] != 'none' else 'results/r145/L/final.pt'}", map_location='cpu', weights_only=False); LSD[w] = {k: (t.float().to(DEV) if not (d['lora'] == 'none' and k.endswith('.B')) else torch.zeros_like(t).float().to(DEV)) for k, t in st_['lora'].items()}; d['step'] = st_.get('step'); d['tensors'] = len(LSD[w])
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
WK = ('P',); KEYS = [(w, wr, s_) for w in WS for wr in WK for s_ in ('own', 'other')]
FIRST = [True]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}; VCc = vision_all(S)
    z = np.load(tlp(v)); T30 = [(int(a), int(b)) for a, b in z['tiles']]; kends = [b - 1 for a, b in T30]; nT = len(kends); sp = np.array(T30, float)
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; Wu = np.load(tlp(u))['tile'].astype(np.float32); io = [min(int(t * len(Wu) / nT), len(Wu) - 1) for t in range(nT)]
    with torch.no_grad(): SOFT = {(w, s_): PRJ[w](torch.from_numpy(x_).to(DEV)) for w in WS for s_, x_ in (('own', z['tile'].astype(np.float32)), ('other', Wu[io]))}
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {}; RAW = {key: [None] * nT for key in KEYS}; TPOS = [maxpos(S, ke) + 1 for ke in kends]
    if FIRST[0]:
        for w in WS: use(w); cur = LZ.state(); SM[f'lora_swap_maxdiff_{w}'] = max(float((cur[k] - LSD[w][k].cpu()).abs().max()) for k in cur)
    t1 = time.time()
    for w in WS:
        use(w)
        for s_ in ('own', 'other'):
            RAW[(w, 'P', s_)] = [write_pre(SOFT[(w, s_)][t], TPOS[t]) for t in range(nT)]
        if FIRST[0]:
            mx = 0.0
            for t in [t for t in (0, 7, 30) if t < nT]:
                a_ = write_pre(SOFT[(w, 'own')][t], QMP + 1 + GWS * t); b_ = write1_m117(SOFT[(w, 'own')][t], t); mx = max(mx, max(float((a_[li][x_].float() - b_[li][x_].float()).abs().max()) for li in FULL for x_ in (0, 1)))
            SM[f'prefix_writer_offline_slots_vs_m117_write1_maxdiff_{w}'] = mx
    tim['prefix_writes'] = round(time.time() - t1, 1)
    SIDE_AT = {}
    pass   # ovo-149: no stream-state (S) writes
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; p = (maxpos(S, k) + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            for w in WS:
                use(w)
                for s_ in ('own', 'other'):
                    with LZ.on(): lm(inputs_embeds=torch.cat([EV[:1], SOFT[(w, s_)][t], EV[1:]])[None], position_ids=p, past_key_values=cache, use_cache=True)
                    RAW[(w, 'S', s_)][t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                    for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                    set_lin(cache, st_lin)
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]
    with torch.no_grad():
        nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
        t1 = time.time(); cache, lay, st = stream100(S, int(SIDX[v]), VCc, nsched, nsec, hook=hook); tim['stream'] = round(time.time() - t1, 1); del VCc
        G = groups_for(nT); nG = len(G)
        SEC = {key: sec_mean({li: torch.cat([RAW[key][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[key][t][li][1] for t in range(nT)]) for li in FULL}, G) for key in RAW}; del RAW
        EV_G = {}
        for i in qs:
            if QALL[i]['ev_a'] is None or QALL[i]['ev_b'] is None: EV_G[i] = []; continue   # ovo-149: 2 videos have questions without evidence times
            ea, eb = float(QALL[i]['ev_a']), float(QALL[i]['ev_b']); hit = np.where((sp[:, 0] <= eb) & (sp[:, 1] > ea))[0]
            if len(hit) == 0: hit = [int(np.argmin(np.abs(sp.mean(1) - (ea + eb) / 2)))]
            EV_G[i] = [g for g, mem in enumerate(G) if set(mem) & set(int(h) for h in hit)]
        SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
        if FIRST[0]:
            Ez = {li: (SEC[KEYS[0]][0][li][0][:, :, :0], SEC[KEYS[0]][0][li][1][:, :, :0]) for li in FULL}; ok = tot = 0
            for i in qs[:3]:
                for k in range(4): ok += int(rd(cache, mp, SID[(i, k)], Ez, {}) == rd(cache, mp, SID[(i, k)])); tot += 1
            SM['empty_section_equals_r0'] = f'{ok}/{tot}'; SM['pass'] = bool(ok == tot and max(SM[f'lora_swap_maxdiff_{w}'] for w in WS) == 0.0 and max(SM[f'prefix_writer_offline_slots_vs_m117_write1_maxdiff_{w}'] for w in WS) == 0.0); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
        t1 = time.time()
        for i in qs:
            L_ = LG[i]
            for k in range(4):
                L_[f'r0@o{k}'] = rd(cache, mp, SID[(i, k)])
                try:
                    for w, wr, s_ in KEYS:
                        for g_ in GATES[w]:
                            MG.GATE['g'].data.fill_(g_); L_[f'g{g_}:{w}:{wr}:{s_}@o{k}'] = rd(cache, mp, SID[(i, k)], *SEC[(w, wr, s_)])
                finally: MG.GATE['g'].data.zero_()
        tim['reads_full'] = round(time.time() - t1, 1); t1 = time.time()
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, ev_groups=EV_G[i], lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, other=u, nC=nC, nT=nT, G=nG, P=P, mp=mp, TPOS_first_last=[TPOS[0], TPOS[-1]], QMP=QMP, len_pq=len(pq), offline_slot_first_last=[QMP + 1, QMP + GWS * nT], sec=tim, budget=dict(carved=st['over_base_max']), smoke=SM, write_sides=WS, gate=GV,
                lay=[{k_: lay[j][k_] for k_ in ('P', 'old', 'rec')} for j in range(len(FULL))], gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {k: sum(int(np.argmax(r['lg'][k + '@o0'])) == r['gt'] for r in rows) for k in ['r0'] + [f'g{g_}:{w}:{wr}:{s_}' for w, wr, s_ in KEYS for g_ in GATES[w]]}, flush=True)
    del S, cache, SEC; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE151', flush=True); sys.stdout.flush(); os._exit(0)
