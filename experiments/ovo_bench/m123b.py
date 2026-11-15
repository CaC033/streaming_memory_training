"""ovo-123 addition (m123b, lead 2026-11-15, added after the frozen reading): same stream / W1 writes as m123.py; reads r0, W1 own / other (ordinary
softmax) and the constant-gate separate softmax (g = 0.1 / 0.2 / 0.4, W1, own / other), ALL in the 4 cyclic option orders; attention of the
question's last token for r0 (prefix / detail store / recent window / question) and for the gated read g = 0.2 own (path 1 shares over the keys
without the section; path 2 evidence-group share / uniform). No W2, no masked reads. Original m123 docstring follows.
ovo-123 (2026-11-15): detail store and segment section read together, no training. LVBench = ovo-51's 20 videos / 314 questions, the B1-like
stream at the 8K budget with the 512-entry segment section carved out, questions at the stream end (stream, prompt, letter scores = m116e.py /
m111e.py). Write side: projector results/r104/warm/final.pt + the ovo-121 arm Dft key/value LoRA (results/r121/Dft/final.pt, key 'lora'),
active only while a segment's 10 entries are written; no gates or other trained parts.
Two ways of writing the 10 entries of segment t (<|vision_start|> + 8 soft tokens + <|vision_end|>):
  W1 = from the prompt-prefix state of the offline training (m117/m118/m121: pq, 15 tokens, full-attention KV + DeltaNet state of pq only),
       position ids TPOS[t] .. TPOS[t] + 9 with TPOS[t] = maxpos(stream, last chunk of segment t) + 1 (the system's position of that segment).
  W2 = side forward from the current stream state at the end of segment t, same positions (m116e hook), cut out right after.
Both: per-segment entries merged into at most 51 groups (m104lib.groups_for + sec_mean: plain mean of K and of V per group) -> section of
<= 510 entries. The question tokens sit at mp + 1 .. with mp = maxpos(stream end) (as all in-system reads). Other video = next video of
data/qsel51.json, segment t <- partner segment floor(t * n_partner / n_own) (ovo-117 pairing), written the same way at the same positions.
Reads per question (all in one job per video, letter scores = m38lib.lscore via m90lib.qpass, one read at a time):
  r0 carved_none: prefix + detail store + recent window, no section;  r1 own / r2 other: + section, ordinary single softmax (empty bias dict ->
  m90lib.attn90), W1 and W2;  r3 m111g separate softmax over the section x constant gate g (0.1, 0.2, 0.4 for every layer and head), own / other,
  W1;  r4 detail store masked (prefix + recent window, m104lib.masked_kv): none / own / other, W1 and W2.  r0-r2 and r4 in all 4 cyclic option
  orders, r3 original order.  Attention probe on r1 own (W1 and W2, original order): last prompt token, head-averaged softmax mass per layer on
  prefix / detail store / recent window / section / question tokens, and the evidence groups' share of the section mass.
Checks (first video of every job): section of length 0 -> read equals r0 bitwise (3 questions x 4 orders); W1 writer at the offline slots
(QMP+1+10t) equals the m117 write1 code (LoRA on) bitwise (3 segments)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r123/lvb_b')
ap.add_argument('--lora', default='results/r121/Dft/final.pt'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m111g as MG
import m90lib as _m9
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); TL = f'{B}/results/r101/r83v/v'; GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', '')
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
proj = load_proj100(f'{B}/results/r104/warm/final.pt'); proj.eval()
st_ = torch.load(f'{B}/{args.lora}', map_location='cpu', weights_only=False); NLORA = LZ.load(st_['lora']); LSTEP = st_.get('step')
assert bool((MG.GATE['g'] == 0).all()); print('LoRA', args.lora, 'step', LSTEP, 'tensors', NLORA, 'gpu', GPU, flush=True)
def rd(cache, mp, sid, E=None, BZ=None): return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]
def rot(x, k): return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % 4)
# ---- offline prompt-prefix state (pq) for W1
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
# ---- attention probe (plain reads only)
PROBE = {'on': False, 'p': {}}; _prevA = _m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attnP(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if PROBE['on'] and _m9.TRN['on'] and li in FULL:
        Hq, Hk = query.shape[1], key.shape[1]; sc_ = kw.get('scaling', getattr(module, 'scaling', None)); k_ = key[0]; bz = _m9.TRN['bias'].get(li)
        if bz is not None: nq = query.shape[2]; nc = key.shape[2] - nq; a0 = nc - bz.shape[0]; k_ = torch.cat([k_[:, :a0], k_[:, nc:]], 1)   # gated: path 1 keys (section cut out)
        s = torch.einsum('hd,hnd->hn', query[0, :, -1].float(), k_.float().repeat_interleave(Hq // Hk, 0)) * sc_; PROBE['p'][li] = torch.softmax(s, -1).mean(0).cpu()
    return _prevA(module, query, key, value, attention_mask, **kw)
_m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attnP
FIRST = [True]; GV = (0.1, 0.2, 0.4)
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}; VCc = vision_all(S)
    z = np.load(f'{TL}/{v}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; kends = [b - 1 for a, b in T30]; nT = len(kends); sp = np.array(T30, float)
    TPOS = [maxpos(S, ke) + 1 for ke in kends]
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32); io = [min(int(t * len(Wu) / nT), len(Wu) - 1) for t in range(nT)]
    with torch.no_grad(): SOFT = {'own': proj(torch.from_numpy(z['tile'].astype(np.float32)).to(DEV)), 'other': proj(torch.from_numpy(Wu[io]).to(DEV))}
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; ATT = {i: {} for i in qs}; SM = {}
    t1 = time.time(); RAW = {('W1', s_): [write_pre(SOFT[s_][t], TPOS[t]) for t in range(nT)] for s_ in SOFT}; tim['w1'] = round(time.time() - t1, 1)
    if FIRST[0]:
        mx = 0.0
        for t in [t for t in (0, 7, 30) if t < nT]:
            a_ = write_pre(SOFT['own'][t], QMP + 1 + GWS * t); b_ = write1_m117(SOFT['own'][t], t); mx = max(mx, max(float((a_[li][w].float() - b_[li][w].float()).abs().max()) for li in FULL for w in (0, 1)))
        SM['w1_offline_slots_vs_m117_write1_maxdiff'] = mx
    SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; p = (maxpos(S, k) + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            for s_ in SOFT:
                with LZ.on(): lm(inputs_embeds=torch.cat([EV[:1], SOFT[s_][t], EV[1:]])[None], position_ids=p, past_key_values=cache, use_cache=True)
                RAW[('W2', s_)][t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                set_lin(cache, st_lin)
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]
    with torch.no_grad():
        nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
        t1 = time.time(); cache, lay, st = stream100(S, int(SIDX[v]), VCc, nsched, nsec); tim['stream'] = round(time.time() - t1, 1); del VCc
        G = groups_for(nT); nG = len(G)
        SEC = {key: sec_mean({li: torch.cat([RAW[key][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[key][t][li][1] for t in range(nT)]) for li in FULL}, G) for key in RAW}; del RAW
        EV_G = {}
        for i in qs:
            ea, eb = float(QALL[i]['ev_a']), float(QALL[i]['ev_b']); hit = np.where((sp[:, 0] <= eb) & (sp[:, 1] > ea))[0]
            if len(hit) == 0: hit = [int(np.argmin(np.abs(sp.mean(1) - (ea + eb) / 2)))]
            EV_G[i] = [g for g, mem in enumerate(G) if set(mem) & set(int(h) for h in hit)]
        SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
        if FIRST[0]:
            Ez = {li: (SEC[('W1', 'own')][0][li][0][:, :, :0], SEC[('W1', 'own')][0][li][1][:, :, :0]) for li in FULL}; ok = tot = 0
            for i in qs[:3]:
                for k in range(4): ok += int(rd(cache, mp, SID[(i, k)], Ez, {}) == rd(cache, mp, SID[(i, k)])); tot += 1
            SM['empty_section_equals_r0'] = f'{ok}/{tot}'; SM['pass'] = bool(ok == tot and SM['w1_offline_slots_vs_m117_write1_maxdiff'] == 0.0); print('CHECK', json.dumps(SM), flush=True)
            FIRST[0] = False
        def regions(p_, j, nb):
            Pn, no, rc = lay[j]['P'], lay[j]['old'], lay[j]['rec']; nc = Pn + no + rc + nb; assert p_.shape[0] > nc
            return [round(float(p_[:Pn].sum()), 5), round(float(p_[Pn:Pn + no].sum()), 5), round(float(p_[Pn + no:Pn + no + rc].sum()), 5), round(float(p_[Pn + no + rc:nc].sum()), 5), round(float(p_[nc:].sum()), 5)]
        t1 = time.time()
        for i in qs:
            L_ = LG[i]
            for k in range(4):
                if k == 0: PROBE['on'] = True; PROBE['p'] = {}
                L_[f'r0@o{k}'] = rd(cache, mp, SID[(i, k)])
                if k == 0: PROBE['on'] = False; ATT[i]['r0'] = {str(li): regions(PROBE['p'][li].double(), j, 0) for j, li in enumerate(FULL)}
                for s_ in ('own', 'other'): L_[f'W1:{s_}@o{k}'] = rd(cache, mp, SID[(i, k)], SEC[('W1', s_)][0], {})
                for gv in GV:
                    MG.GATE['g'].data.fill_(gv)
                    try:
                        for s_ in ('own', 'other'):
                            pr = (k == 0 and s_ == 'own' and gv == 0.2)
                            if pr: PROBE['on'] = True; PROBE['p'] = {}; MG.GATE['probe'] = {}
                            L_[f'g{gv}:W1:{s_}@o{k}'] = rd(cache, mp, SID[(i, k)], *SEC[('W1', s_)])
                            if pr:
                                PROBE['on'] = False; a_ = {}
                                for j, li in enumerate(FULL):
                                    gm = MG.GATE['probe'][li].double().mean(0).view(nG, GWS).sum(1); evs = float(gm[EV_G[i]].sum()) / float(gm.sum())
                                    a_[str(li)] = regions(PROBE['p'][li].double(), j, 0) + [round(evs / (len(EV_G[i]) / nG), 4)]
                                ATT[i]['g0.2'] = a_; MG.GATE['probe'] = None
                    finally: MG.GATE['g'].data.zero_()
        tim['reads_full'] = round(time.time() - t1, 1); tim['reads_masked'] = 0.0
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, ev_groups=EV_G[i], lg=LG[i], att=ATT[i]) for i in qs]
    vrow = dict(kind='video', video=v, other=u, nC=nC, nT=nT, G=nG, P=P, mp=mp, TPOS_first_last=[TPOS[0], TPOS[-1]], QMP=QMP, sec=tim, budget=dict(carved=st['over_base_max']), smoke=SM,
                lay=[{k_: lay[j][k_] for k_ in ('P', 'old', 'rec')} for j in range(len(FULL))], gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {k: sum(int(np.argmax(r['lg'][k + '@o0'])) == r['gt'] for r in rows) for k in ('r0', 'W1:own', 'W1:other', 'g0.2:W1:own', 'g0.2:W1:other')}, flush=True)
    del S, cache, SEC; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE', flush=True)
