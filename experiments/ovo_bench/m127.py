"""ovo-127 (2026-11-16): the full system on LVBench with the new write side, no training. Setup = ovo-123 (code adapted from m123.py / m123b.py):
LVBench = ovo-51's 20 videos / 314 questions, the B1-like stream at the 8K budget with the 512-entry segment section carved out, questions at the
stream end (stream, prompt, letter scores as m123.py). Segment t's 10 entries (<|vision_start|> + 8 soft tokens + <|vision_end|>) are written by
a side forward from the CURRENT STREAM STATE at the end of segment t (m123's W2 / m116e hook), cut out right after, with the K/V LoRA active only
in that side forward; per-segment entries merged into at most 51 groups (m104lib.groups_for + sec_mean) -> section of <= 510 entries.
Two write sides, both written in the SAME stream pass and read in the same job:
  N = ovo-125 B2 projector (results/r125/B2/final.pt) + the ovo-126 K/V LoRA (results/r126/L/final.pt);
  O = ovo-104 projector (results/r104/warm/final.pt) + the ovo-121 arm Dft LoRA (results/r121/Dft/final.pt), as ovo-123.
The LoRA weights are swapped inside the hook before each write side's side forwards (the stream itself never runs with the LoRA on).
Other video = next video of data/qsel51.json, segment t <- partner segment floor(t * n_partner / n_own), same positions (ovo-117 / ovo-123 pairing).
Reads per question, one read at a time, all 4 cyclic option orders (m38lib.lscore via m90lib.qpass):
  r0 = prefix + detail store + recent window, no section (once per job);
  <W>:own / <W>:other = + section, ordinary single softmax (empty bias dict);
  g0.2:<W>:own / other = + section through m111g's separate softmax over the section x constant gate 0.2 (every layer and head);
  masked_none, masked_<W>:own / other = detail store masked (prefix + recent window only, m104lib.masked_kv), ordinary softmax (diagnostic).
Checks (first video of every job): section of length 0 -> read equals r0 bitwise (3 questions x 4 orders); the LoRA tensors in the model after a
swap equal the file's (both write sides)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r127/lvb'); ap.add_argument('--smoke', type=int, default=0)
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
WS = dict(N=dict(proj='results/r125/B2/final.pt', lora='results/r126/L/final.pt'), O=dict(proj='results/r104/warm/final.pt', lora='results/r121/Dft/final.pt')); PRJ = {}; LSD = {}
for w, d in WS.items():
    PRJ[w] = load_proj100(f"{B}/{d['proj']}"); PRJ[w].eval(); st_ = torch.load(f"{B}/{d['lora']}", map_location='cpu', weights_only=False); LSD[w] = {k: t.float().to(DEV) for k, t in st_['lora'].items()}; d['step'] = st_.get('step'); d['tensors'] = len(LSD[w])
def use(w): n = LZ.load(LSD[w]); assert n == 24, n
assert bool((MG.GATE['g'] == 0).all()); print('WRITE SIDES', json.dumps(WS), 'gpu', GPU, flush=True); GV = 0.2
def rd(cache, mp, sid, E=None, BZ=None): return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]
def rot(x, k): return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % 4)
FIRST = [True]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}; VCc = vision_all(S)
    z = np.load(f'{TL}/{v}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; kends = [b - 1 for a, b in T30]; nT = len(kends); sp = np.array(T30, float)
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32); io = [min(int(t * len(Wu) / nT), len(Wu) - 1) for t in range(nT)]
    with torch.no_grad(): SOFT = {(w, s_): PRJ[w](torch.from_numpy(x_).to(DEV)) for w in WS for s_, x_ in (('own', z['tile'].astype(np.float32)), ('other', Wu[io]))}
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {}; RAW = {key: [None] * nT for key in SOFT}
    if FIRST[0]:
        for w in WS: use(w); cur = LZ.state(); SM[f'lora_swap_maxdiff_{w}'] = max(float((cur[k] - LSD[w][k].cpu()).abs().max()) for k in cur)
    SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; p = (maxpos(S, k) + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            for w in WS:
                use(w)
                for s_ in ('own', 'other'):
                    with LZ.on(): lm(inputs_embeds=torch.cat([EV[:1], SOFT[(w, s_)][t], EV[1:]])[None], position_ids=p, past_key_values=cache, use_cache=True)
                    RAW[(w, s_)][t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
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
            ea, eb = float(QALL[i]['ev_a']), float(QALL[i]['ev_b']); hit = np.where((sp[:, 0] <= eb) & (sp[:, 1] > ea))[0]
            if len(hit) == 0: hit = [int(np.argmin(np.abs(sp.mean(1) - (ea + eb) / 2)))]
            EV_G[i] = [g for g, mem in enumerate(G) if set(mem) & set(int(h) for h in hit)]
        SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
        if FIRST[0]:
            Ez = {li: (SEC[('N', 'own')][0][li][0][:, :, :0], SEC[('N', 'own')][0][li][1][:, :, :0]) for li in FULL}; ok = tot = 0
            for i in qs[:3]:
                for k in range(4): ok += int(rd(cache, mp, SID[(i, k)], Ez, {}) == rd(cache, mp, SID[(i, k)])); tot += 1
            SM['empty_section_equals_r0'] = f'{ok}/{tot}'; SM['pass'] = bool(ok == tot and max(SM[f'lora_swap_maxdiff_{w}'] for w in WS) == 0.0); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
        t1 = time.time()
        for i in qs:
            L_ = LG[i]
            for k in range(4):
                L_[f'r0@o{k}'] = rd(cache, mp, SID[(i, k)])
                for w in WS:
                    for s_ in ('own', 'other'): L_[f'{w}:{s_}@o{k}'] = rd(cache, mp, SID[(i, k)], SEC[(w, s_)][0], {})
                MG.GATE['g'].data.fill_(GV)
                try:
                    for w in WS:
                        for s_ in ('own', 'other'): L_[f'g{GV}:{w}:{s_}@o{k}'] = rd(cache, mp, SID[(i, k)], *SEC[(w, s_)])
                finally: MG.GATE['g'].data.zero_()
        tim['reads_full'] = round(time.time() - t1, 1); t1 = time.time()
        set_kv(cache, masked_kv(cache, lay))
        for i in qs:
            for k in range(4):
                LG[i][f'masked_none@o{k}'] = rd(cache, mp, SID[(i, k)])
                for w in WS:
                    for s_ in ('own', 'other'): LG[i][f'masked_{w}:{s_}@o{k}'] = rd(cache, mp, SID[(i, k)], SEC[(w, s_)][0], {})
        tim['reads_masked'] = round(time.time() - t1, 1)
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, ev_groups=EV_G[i], lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, other=u, nC=nC, nT=nT, G=nG, P=P, mp=mp, sec=tim, budget=dict(carved=st['over_base_max']), smoke=SM, write_sides=WS, gate=GV,
                lay=[{k_: lay[j][k_] for k_ in ('P', 'old', 'rec')} for j in range(len(FULL))], gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {k: sum(int(np.argmax(r['lg'][k + '@o0'])) == r['gt'] for r in rows) for k in ('r0', 'N:own', 'N:other', 'O:own', 'O:other', 'g0.2:N:own', 'g0.2:N:other')}, flush=True)
    del S, cache, SEC; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE127', flush=True)
