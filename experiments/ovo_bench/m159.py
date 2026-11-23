"""ovo-159 (2026-11-23, no training, no segments): same-budget layout test on 2B, full LVBench (103 videos, 1,549 q). Code = m158.py
with only the variant list. Four streams per video, same job, same later-use score and per-(layer, KV head) selection:
  base = B1 at 8K: long-term store in layers 3/7/11 at 2x (the late layers' share moved there), 15/19/23 prefix + window
  e8   = 8K, store in layers 3/7/11 at 1x, 15/19/23 prefix + window, the late layers' share left unused
  b4   = B1 at 4K
  e4   = 4K, layers 3/7/11 at 1x, late share unused
Q (question only) read as before. Original m158 docstring follows."""
"""ovo-158 (2026-11-22, no training, no segments): smaller budgets on 2B, full LVBench (103 videos, 1,549 q). Code = m157.py with only
a per-variant budget. Five streams per video, same job (budget M = average old+recent entries per full-attention layer, as MBUD):
  base    = B1 at M = MBUD (8K): per-(layer, KV head) selection, store in layers 3/7/11 at 2x, 15/19/23 prefix + window
  b4      = B1 at MBUD/2 (4K): early layers hold as many entries as a 1x store at 8K (answers 'is 2x needed')
  Sall4   = one selection shared by the 6 store units at 4K
  b2      = B1 at MBUD/4 (2K)
  Sall2   = shared selection at 2K
Q (question only) read as before. Original m157 docstring follows."""
"""ovo-157 (2026-11-22, no training, no segments): per-unit vs fully shared selection on 2B, full LVBench (103 videos, 1,549 q).
Code = m155.py with only the variant list, one retention mode and no extra masked reads. Two streams per video, same job:
  base = B1 (frozen later-use score, top-k per (layer, KV head); store in layers 3/7/11 at 2x, 15/19/23 prefix + window)
  Sall = same layout and frozen score, but one selection shared by all store units (3 layers x 2 KV heads = 6 units): rank = score
         summed over the 6 units, so every store layer keeps the same tokens (2B analogue of ovo-65 S2, 9B 314-q subset: per-unit +3.5
         [-1.5, +8.8] over shared).
Q (question only) read as before. Original m155 docstring follows."""
"""ovo-155 (2026-11-21, no training, no segments): 2B versions of the 9B score-design and read-layer ablations, full LVBench (103 videos,
1,549 q). Code = m150.py (ovo-150) with only: the variant list, three retention modes and two masked reads. Five streams per video, same job:
  base    = B1 (ovo-150 base, frozen later-use score, top-k per (layer, KV head))
  Aage    = score keeps accumulating while the entry stays in the cache (recent window and store); ranking = accumulated / age in chunks
            since the token's chunk arrived (ovo-06 age-normalised, 9B -9.0)
  Adecay  = same accumulation, every chunk all accumulated scores x 2^(-1/300) (half-life 300 s; ovo-06 decay, 9B -2.3)
  Ashared = frozen score summed over the two KV heads; one selection shared by both heads (ovo-66 per-head vs shared, 9B +1.1)
  A1      = store in all 6 full-attention layers at 1x (ovo-150 A1); extra reads on this stream: A1mF = stored entries masked (-inf)
            for the question in layers 3/7/11, A1mB = masked in 15/19/23 (2B analogue of ovo-67, 9B: first 4 layers -20.3, last 4 +0.0)
Q (question only) is read as in ovo-150; the C read is dropped (done in ovo-150). Original m150 docstring follows."""
"""ovo-150 (2026-11-19, no training, no segments): ablations of the 2B detail store on full LVBench (103 videos, 1,549 q). Per video the frames,
the prompt and the vision features are built once (m130 / m38lib Vid + build_inp + build_gpu + vision_all) and the stream is run five times with
stream150 = m100lib.stream100 copied verbatim plus two switches (placement FACL and retention score), no segment section (nsec = 0):
  base  = B1 analogue: long store in full-attention layers 3/7/11 at 2x budget, 15/19/23 prefix + recent window only; retention = frozen later-use
          attention score, top-k per (layer, KV head)  [= m100lib default]
  A1    = long store in all 6 full-attention layers at 1x budget (same total entries)
  A2    = long store only in layers 15/19/23 at 2x budget
  Brand = base placement, retention score = uniform random number drawn once when the entry leaves the recent window
  Brec  = base placement, retention score = token position (keeps the newest entries)
Reads (4 cyclic option orders, letter scores as m130 rd): each stream's store alone; plus on the base stream
  C     = read-time bias on the stored entries of each store layer: b = log(score + 1e-6) - mean over that head's stored entries (beta = 1, not tuned),
          added to the attention logits of all question tokens for those columns only (per KV head, shared by its query heads)
  Q     = question only: offline prompt-prefix cache pq + question (no video), as m130's cq.
Smoke (--smoke N): shortest video, N questions; checks stream150(base) == stream100 bitwise (keys/values of all 6 layers) and C with zero bias ==
base read bitwise."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r159/lvb'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m100lib, m90lib
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL}); SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
NL = len(FULL); FBASE = list(m100lib.FACL)
E1 = [1 if f > 0 else 0 for f in FBASE]; assert sum(1 for f in FBASE if f > 0) == 3
VARS = [('base', FBASE, 'score', 1), ('b4', FBASE, 'score', 2), ('e4', E1, 'score', 2)]   # e8 dropped 2026-11-23 before eval started (user agreed: same as ovo-155 'stored hidden in 15/19/23')
DEC = 2.0 ** (-1.0 / 300)
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, None, None, lens=False, scorer=lscore)[0]]
def rot(x, k): return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % 4)
@torch.no_grad()
def stream150(S, seed, VCc, nsched, nsec, facl, ret):
    """m100lib.stream100 verbatim (hook/track removed) + ret switch on the score of entries leaving the recent window; returns oscr too."""
    FACL_ = facl; nstore = sum(1 for f in FACL_ if f > 0); torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; cache = fwd(S, 0, P, None); NKV = cache.layers[FULL[0]].keys.shape[1]; NKVH['n'] = NKV
    otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    st = dict(over_base_max=-10 ** 9, n_evict=0); vc = {f: 0 for f in set(FACL_) if f > 0}
    pchk = torch.full((S['spans'][-1][1],), -1, dtype=torch.long, device=DEV)
    for k_, (a_s, b_s) in enumerate(S['spans']): pchk[a_s:b_s] = k_
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        nprev = len(rtok)
        rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        mrec = torch.cat([torch.ones(nprev, dtype=torch.bool, device=DEV), torch.zeros(L, dtype=torch.bool, device=DEV)])
        H = CAP['H']
        if ret == 'decay':
            for j in range(NL): ruse[j] = ruse[j] * DEC; oscr[j] = oscr[j] * DEC
        for j, li in enumerate(FULL):
            ruse[j] = torch.cat([ruse[j], torch.zeros(NKV, L, device=DEV)], 1)
            if FACL_[j] == 0: continue
            a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=128), cache.layers[li].keys)
            if nprev:
                o = P + otok[j].shape[1]; ix = o + mrec.nonzero().squeeze(1)
                ruse[j][:, mrec] += a_[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1)
            no_ = otok[j].shape[1]
            if ret in ('age', 'decay') and no_:   # unfrozen: stored entries keep collecting attention from later chunks
                oscr[j] = oscr[j] + a_[:, :, P:P + no_].sum(1).view(NKV, -1, no_).sum(1)
            del a_
        nf = 0
        while True:
            rc = rchk[nf:]; rchunks = torch.unique(rc)
            if len(rc) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); nf += int((rc == kk).sum())
        lv = rtok[:nf]; nrec = len(rtok) - nf; base = max(0, nsched[k] - P - nrec)
        for f in vc: vc[f] = min(f * base, vc[f] + nf)
        ns = int(nsec[k]); carve = (NL * ns + nstore - 1) // nstore; tot = 0
        if ret == 'rand': newsc = [torch.rand(NKV, nf, device=DEV) for _ in FULL]
        elif ret == 'recent': newsc = [lv[None].expand(NKV, -1).float() for _ in FULL]
        else: newsc = [ruse[j][:, :nf] for j in range(NL)]
        if ret == 'sharedall':   # one ranking for all store units: score summed over store layers and KV heads
            SJ = [j for j in range(NL) if FACL_[j] > 0]; j0 = SJ[0]
            for j in SJ: assert otok[j].shape == otok[j0].shape and bool((otok[j] == otok[j0]).all()) and FACL_[j] == FACL_[j0]
            SALL = sum(torch.cat([oscr[j], newsc[j]], 1).sum(0) for j in SJ)
        for j, li in enumerate(FULL):
            Lr = cache.layers[li]; no = otok[j].shape[1]; N_ = Lr.keys.shape[2]; assert N_ == P + no + len(rtok)
            r0 = P + no
            ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1); ccol = torch.cat([P + torch.arange(no, device=DEV)[None].expand(NKV, -1), (r0 + torch.arange(nf, device=DEV))[None].expand(NKV, -1)], 1)
            cscr = torch.cat([oscr[j], newsc[j]], 1)
            f = FACL_[j]; capj = 0 if f == 0 else max(0, min(f * base, vc[f]) - carve); nc_ = ctok.shape[1]
            if nc_ > capj:
                if ret == 'age': rank = cscr / (k - pchk[ctok] + 1).clamp(min=1).float()
                elif ret == 'shared': rank = cscr.sum(0, keepdim=True).expand(NKV, -1)
                elif ret == 'sharedall': rank = SALL[None].expand(NKV, -1)
                else: rank = cscr
                ki = rank.topk(capj, dim=1).indices if capj > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV); st['n_evict'] += 1
            else: ki = torch.arange(nc_, device=DEV)[None].expand(NKV, -1)
            ki = ki.gather(1, ctok.gather(1, ki).argsort(1))
            cols = torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), ccol.gather(1, ki), (r0 + nf + torch.arange(nrec, device=DEV))[None].expand(NKV, -1)], 1)
            if cols.shape[1] != N_ or not bool((cols == torch.arange(N_, device=DEV)[None]).all()):
                ix = cols[None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
            otok[j] = ctok.gather(1, ki); oscr[j] = cscr.gather(1, ki); ruse[j] = ruse[j][:, nf:]; tot += Lr.keys.shape[2]
        rtok = rtok[nf:]; rchk = rchk[nf:]
        btot = sum(P + len(rtok) + (min(f * base, vc[f]) if f > 0 else 0) for f in FACL_); tot += NL * ns
        assert tot <= btot, ('budget', k, tot, btot); st['over_base_max'] = max(st['over_base_max'], tot - btot)
    for j in range(NL): assert bool((otok[j][:, 1:] > otok[j][:, :-1]).all())
    lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]
    return cache, lay, st, oscr
# ---- C: per-head read-time bias on the stored columns of each store layer
BIAS = {}
_att90 = m90lib.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn150(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if not (m90lib.TRN['on'] and li in BIAS): return _att90(module, query, key, value, attention_mask, **kw)
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk = query.shape[1], key.shape[1]; rep = Hq // Hk
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    m = torch.zeros(nq, nk, dtype=torch.float32, device=query.device).masked_fill(j > nc + i, float('-inf'))
    s0, Bh = BIAS[li]; no = Bh.shape[1]; M = m[None].repeat(Hq, 1, 1); M[:, :, s0:s0 + no] += Bh.float().repeat_interleave(rep, 0)[:, None, :]
    m90lib.TRN['calls'] += 1; sc_ = kw.get('scaling', getattr(module, 'scaling', None))
    return m90lib.m78lib._sdpa(module, query, key, value, M.to(query.dtype)[None], dropout=0.0, scaling=sc_, is_causal=False)
m90lib.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn150
def set_bias(lay, oscr, zero=False):
    BIAS.clear()
    for j, li in enumerate(FULL):
        if lay[j]['old'] == 0: continue
        s = oscr[j].float(); b = torch.log(s + 1e-6); b = b - b.mean(1, keepdim=True)
        BIAS[li] = (lay[j]['P'], torch.zeros_like(b) if zero else b)
with torch.no_grad(): cq = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
FIRST = [True]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {'prep': 0.0}; VCc = vision_all(S); tim['prep'] = round(time.time() - t0, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {}; LAY = {}
    SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
    nsched = [min(MBUD, S['spans'][k_][1]) for k_ in range(nC)]; nsec = [0] * nC
    with torch.no_grad():
        for i in qs:
            for k in range(4): LG[i][f'Q@o{k}'] = rd(cq, len(pq) - 1, SID[(i, k)])
        for name, facl, ret, dv in VARS:
            nsv = [min(MBUD // dv, S['spans'][k_][1]) for k_ in range(nC)]
            t1 = time.time(); cache, lay, st, oscr = stream150(S, int(SIDX[v]), VCc, nsv if dv > 1 else nsched, nsec, facl, ret); tim[f'stream_{name}'] = round(time.time() - t1, 1); LAY[name] = [d['old'] for d in lay]
            if FIRST[0] and name == 'base':
                ref, lay0, st0 = stream100(S, int(SIDX[v]), VCc, nsched, nsec)
                SM['stream150_base_eq_stream100'] = bool(all(torch.equal(cache.layers[li].keys, ref.layers[li].keys) and torch.equal(cache.layers[li].values, ref.layers[li].values) for li in FULL)); del ref
            for i in qs:
                for k in range(4): LG[i][f'{name}@o{k}'] = rd(cache, mp, SID[(i, k)])
            if name == 'base':
                if FIRST[0]:
                    set_bias(lay, oscr, zero=True); eq = sum(int(rd(cache, mp, SID[(i, 0)]) == LG[i]['base@o0']) for i in qs); BIAS.clear(); SM['C_zero_bias_eq_base'] = f'{eq}/{len(qs)}'
            if False:   # ovo-155 masked reads, off here
                for tag, lis in (('A1mF', FULL[:NL // 2]), ('A1mB', FULL[NL // 2:])):
                    BIAS.clear()
                    for j, li in enumerate(FULL):
                        if li in lis and lay[j]['old'] > 0: BIAS[li] = (lay[j]['P'], torch.full((NKVH['n'], lay[j]['old']), float('-inf'), device=DEV))
                    try:
                        for i in qs:
                            for k in range(4): LG[i][f'{tag}@o{k}'] = rd(cache, mp, SID[(i, k)])
                    finally: BIAS.clear()
            del cache, oscr; torch.cuda.empty_cache()
        if FIRST[0]: SM['pass'] = bool(SM['stream150_base_eq_stream100'] and SM['C_zero_bias_eq_base'] == f'{len(qs)}/{len(qs)}'); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, mp=mp, sec=tim, old_per_layer=LAY, smoke=SM, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {n: sum(int(np.argmax(r['lg'][n + '@o0'])) == r['gt'] for r in rows) for n in ['Q'] + [x[0] for x in VARS]}, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('MBUD', MBUD, flush=True); print('FBASE', FBASE, 'E1', E1, flush=True); print('ALL_DONE159', flush=True); sys.stdout.flush(); os._exit(0)
