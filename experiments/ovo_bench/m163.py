"""ovo-163 / T005 reshaped (2026-12-23, review before handoff, Bryan with Claude): run with --vars base,arrival,sum (current score, score on
arrival only, H2O-style running sum; 2026-12-24: w1 dropped, sum added; comment only) after ovo-162 found arrival and all windows tied on 2B. Two changes from the 2026-12-05 version, checks only (no
stream or read changed): the window-mask check (2 extra streams) runs only in the smoke, not on the first video of every part; a failed
check now ends the process with exit code 3 (as m161.py). The stream names in the old docstring below (w3, w30, "about 10 s") predate
m162's final list; the window code is m162's, which ran the full 2B sweep.
ovo-163 / T005 (planned 2026-12-04; conditional on T004 / ovo-162): 9B window confirmation, full LVBench. Code = m162.py with only:
MEMC_MODEL = Qwen3.5-9B (m163.slurm), outdir r163, and the stream list chosen on the command line (--vars, default
base,arrival + the best window of ovo-162 / T009b, to be filled in (2026-12-05: running sum no longer needed; any name from m162's list, or wN for a window of N seconds).
The other-video read is off (T003 / ovo-161 gives the 9B content control). m162 docstring follows."""
"""ovo-162 / T004 (2026-12-04, no training, no segments): scoring-window sweep on Qwen3.5-2B, full LVBench (103 videos, 1,549 q).
Code = m161.py (ovo-161) with only: MEMC_MODEL = Qwen3.5-2B (m162.slurm), the variant list and the window modes below. Seven streams per
video, same job, same seed, all in the Later-Use Memory layout (store in layers 3/7/11 at 2x, 15/19/23 prefix + recent window) and top-k
per (layer, KV head); only the attention that counts toward a token's score changes (age = chunks since the token's chunk arrived, 1 chunk = 1 s):
  arrival = only attention from the token's own chunk (the 128 sampled queries of that chunk), nothing later
  w1, w3  = attention from later chunks with age <= 1 / 3, then frozen
  base    = Later-Use Memory as in the paper: all attention while the token is in the recent window (about 10 s), frozen when it leaves
  w30     = as base, and stored entries keep adding attention until age 30, then frozen
  sum     = raw running sum: stored entries keep adding attention for the whole stream, ranked by the sum (H2O-style; no age division)
  rescore = each chunk replaces a token's score by the attention from that chunk alone (recent window and store): judged by the newest
            frames (LiveVLM-style timing, our signal)
The other-video read (m161) runs on the base stream. Smoke adds: w100000 stream == sum stream bitwise (tests the window mask).
m161 docstring follows."""
"""ovo-161 / T003 (2026-12-04, no training, no segments): Qwen3.5-9B main-table rows in one job, full LVBench (103 videos, 1,549 q).
Code = m156.py (ovo-156) with only: MEMC_MODEL = Qwen3.5-9B (set in m161.slurm), the variant list, stream150 also returning the kept
token ids, and one extra read (other). Four streams per video, same job, same seed:
  base   = Later-Use Memory (B1 layout: store in full-attention layers 3/7/11/15 at 2x, 19/23/27/31 prefix + recent window; frozen
           later-use score, top-k per (layer, KV head))
  Brand  = base layout, retention score = uniform random number drawn once when the entry leaves the recent window (ovo-150 Brand)
  Brec   = base layout, keeps the newest entries (ovo-150 Brec)
  DSorig = DeltaS, our implementation (ovo-156 DSorig: chunk state-change score, 4 equal arrival-time spans, all 8 layers at 1x)
Extra read on the base stream:
  other  = the stored (old) entries of every store layer replaced by another video's base store: donor = previous video of this part
           (first video of the part: the next one, by re-streaming its base at the end); per (layer, KV head) the donor's top-n entries by
           score (n = own count, or all if the donor has fewer, own targets then thinned evenly), kept in time order, keys re-rotated from
           the donor's positions to the own stored positions (m78lib.rot_keys); prefix, recent window and Gated DeltaNet state stay own.
Q (question only) read as before. Smoke checks (first video of each job): stream150(base) == stream100 bitwise; other read with the own store
as donor == base read (all questions, original order). Original m156 docstring follows."""
"""ovo-156 (2026-11-21, no training, no segments): DeltaS (arXiv 2609.27470) ported to the 2B stream framework, full LVBench (103 videos,
1,549 q). Code = m155.py with only: the variant list, a 'deltas' retention mode and no extra masked reads. Four streams per video, same job:
  base   = B1 (frozen later-use score, top-k per (layer, KV head), store in layers 3/7/11 at 2x, 15/19/23 prefix + window)
  A1     = later-use score, store in all 6 full-attention layers at 1x
  DSorig = DeltaS as in the 9B reproduction (ovo-02/03, ovo_stream3.py): chunk score = mean over linear-attention layers of
           ||S_after - S_before||_F / ||S_before||_F (recurrent state only), shared by all tokens of the chunk; candidates split into
           4 equal spans of chunk arrival time, equal quota each, highest score first, unused quota to the highest remaining; all 6 layers at 1x
  DSours = the same DeltaS score and 4-span selection inside the B1 layout
Prefix + recent window (1,024) kept as in all our streams. Q (question only) read as before. Original m155 docstring follows."""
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
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r163/lvb'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--vars', default='base,arrival')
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
VARS = [('base', FBASE, 'score'), ('arrival', FBASE, 'arrival'), ('w1', FBASE, 'w1'), ('w3', FBASE, 'w3'), ('w30', FBASE, 'w30'), ('sum', FBASE, 'sum'), ('rescore', FBASE, 'rescore')]
WIN = {'w1': 1, 'w3': 3, 'w30': 30, 'w100000': 100000}
WANT = args.vars.split(','); WIN.update({w: int(w[1:]) for w in WANT if w.startswith('w') and w[1:].isdigit()})
VARS = [(w, FBASE, 'score' if w == 'base' else w) for w in WANT]; assert VARS[0][0] == 'base', 'base first'
NBUCK = 4
def bsel(sc, ch, cap):
    out = []
    for h in range(sc.shape[0]):
        s_, c_ = sc[h], ch[h]; keepm = torch.zeros(len(s_), dtype=torch.bool, device=s_.device)
        t0, t1 = float(c_.min()), float(c_.max()) + 1.0; edges = torch.linspace(t0, t1, NBUCK + 1, device=s_.device)
        bk = torch.bucketize(c_.float(), edges[1:-1], right=True); q = cap // NBUCK
        for jb in range(NBUCK):
            ix = (bk == jb).nonzero().squeeze(1)
            if len(ix): keepm[ix[s_[ix].argsort(descending=True)[:q]]] = True
        left = cap - int(keepm.sum())
        if left > 0:
            rest = (~keepm).nonzero().squeeze(1); keepm[rest[s_[rest].argsort(descending=True)[:left]]] = True
        out.append(keepm.nonzero().squeeze(1))
    return torch.stack(out)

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
    LIN = [i for i in range(len(cache.layers)) if getattr(cache.layers[i], 'recurrent_states', None) is not None]
    if ret == 'deltas': assert len(LIN) == len(cache.layers) - NL, ('LIN', len(LIN))
    dch = torch.zeros(nC, device=DEV)
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        if ret == 'deltas': Sb = {i: cache.layers[i].recurrent_states.clone() for i in LIN}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        if ret == 'deltas':   # DeltaS eq. 3 as in ovo_stream3.py
            dch[k] = min(float(torch.stack([(cache.layers[i].recurrent_states.float() - Sb[i].float()).norm() / Sb[i].float().norm().clamp_min(1e-12) for i in LIN]).mean()), 1e9); del Sb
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
                got = a_[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1)
                if ret == 'rescore': ruse[j][:, mrec] = got
                elif ret == 'arrival': pass
                elif ret in WIN: ruse[j][:, mrec] += got * ((k - rchk[:nprev]) <= WIN[ret]).float()[None]
                else: ruse[j][:, mrec] += got
            if ret == 'arrival':   # own chunk: columns of the L tokens just appended
                o = P + otok[j].shape[1] + nprev; ruse[j][:, nprev:] += a_[:, :, o:o + L].sum(1).view(NKV, -1, L).sum(1)
            no_ = otok[j].shape[1]
            if no_ and ret in ('age', 'decay', 'sum', 'rescore') or (no_ and ret in WIN):
                got = a_[:, :, P:P + no_].sum(1).view(NKV, -1, no_).sum(1)
                if ret == 'rescore': oscr[j] = got
                elif ret in WIN: oscr[j] = oscr[j] + got * ((k - pchk[otok[j]]) <= WIN[ret]).float()
                else: oscr[j] = oscr[j] + got   # age / decay / sum: unfrozen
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
        elif ret == 'deltas': newsc = [dch[rchk[:nf]][None].expand(NKV, -1).clone() for _ in FULL]
        else: newsc = [ruse[j][:, :nf] for j in range(NL)]
        for j, li in enumerate(FULL):
            Lr = cache.layers[li]; no = otok[j].shape[1]; N_ = Lr.keys.shape[2]; assert N_ == P + no + len(rtok)
            r0 = P + no
            ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1); ccol = torch.cat([P + torch.arange(no, device=DEV)[None].expand(NKV, -1), (r0 + torch.arange(nf, device=DEV))[None].expand(NKV, -1)], 1)
            cscr = torch.cat([oscr[j], newsc[j]], 1)
            f = FACL_[j]; capj = 0 if f == 0 else max(0, min(f * base, vc[f]) - carve); nc_ = ctok.shape[1]
            if nc_ > capj:
                if ret == 'age': rank = cscr / (k - pchk[ctok] + 1).clamp(min=1).float()
                elif ret == 'shared': rank = cscr.sum(0, keepdim=True).expand(NKV, -1)
                else: rank = cscr
                ki = bsel(cscr, pchk[ctok], capj) if (ret == 'deltas' and capj > 0) else rank.topk(capj, dim=1).indices if capj > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV); st['n_evict'] += 1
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
    st['otok'] = otok; st['rtok'] = rtok   # T010: entries in memory at question time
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
DD = f'{OD}/../donor'; os.makedirs(DD, exist_ok=True)
def save_donor(v, cache, lay, st, oscr, S):
    """base store of video v on CPU disk: per layer kept keys/values (1, NKV, n, D), token positions (3, NKV, n), scores (NKV, n)."""
    d = dict(video=v, K={}, V={}, pos={}, scr={}, tok={})
    for j, li in enumerate(FULL):
        n = lay[j]['old']
        if n == 0: continue
        P_ = lay[j]['P']; L_ = cache.layers[li]; tok = st['otok'][j]
        d['K'][j] = L_.keys[:, :, P_:P_ + n].cpu(); d['V'][j] = L_.values[:, :, P_:P_ + n].cpu()
        d['pos'][j] = S['pos'][:, 0][:, tok].cpu(); d['scr'][j] = oscr[j].float().cpu(); d['tok'][j] = tok.cpu()
    torch.save(d, f'{DD}/{v}.pt.tmp'); os.replace(f'{DD}/{v}.pt.tmp', f'{DD}/{v}.pt')
def other_kv(cache, lay, st, S, d):
    """kv dict for set_kv: own prefix + donor store re-rotated to own stored positions + own recent window; returns (kv, info)."""
    kv = m90lib.kv_of(cache); info = {}
    for j, li in enumerate(FULL):
        n = lay[j]['old']
        if n == 0: continue
        P_ = lay[j]['P']; K, V = kv[li]; NKV_ = K.shape[1]; tgt = S['pos'][:, 0][:, st['otok'][j]]   # (3, NKV, n) own positions
        Kd, Vd, pd, sd = d['K'][j].to(DEV), d['V'][j].to(DEV), d['pos'][j].to(DEV), d['scr'][j].to(DEV); td = d['tok'][j].to(DEV)
        nd = min(n, Kd.shape[2]); ks, vs = [], []
        for h in range(NKV_):
            od = sd[h].topk(nd).indices; od = od[td[h, od].argsort()]   # donor entries in time (token) order
            tg = torch.arange(n, device=DEV) if nd == n else torch.linspace(0, n - 1, nd, device=DEV).round().long()
            ks.append(m90lib.m78lib.rot_keys(Kd[:, h:h + 1, od], tgt[:, h, tg] - pd[:, h, od])); vs.append(Vd[:, h:h + 1, od])
        kv[li] = (torch.cat([K[:, :, :P_], torch.cat(ks, 1), K[:, :, P_ + n:]], 2), torch.cat([V[:, :, :P_], torch.cat(vs, 1), V[:, :, P_ + n:]], 2))
        info[li] = [n, nd]
    return kv, info
def read_other(cache, lay, st, S, d, qs, mp, SID, tag='other'):
    orig = m90lib.kv_of(cache); kv, info = other_kv(cache, lay, st, S, d); out = {}
    m90lib.set_kv(cache, kv)
    try:
        for i in qs:
            for k in range(4): out[(i, f'{tag}@o{k}')] = rd(cache, mp, SID[(i, k)])
    finally: m90lib.set_kv(cache, orig)
    return out, info
def store_chunks(S, st):
    """T010: chunk (= second) of every entry in memory when the questions are read: per full-attention layer the stored entries
    (NKV, n), and the recent window (shared by all layers). Prompt prefix not included."""
    t2c = np.full(S['spans'][-1][1], -1, dtype=np.int32)
    for k_, (a_s, b_s) in enumerate(S['spans']): t2c[a_s:b_s] = k_
    out = {f'L{li}': t2c[st['otok'][j].cpu().numpy()] for j, li in enumerate(FULL)}
    out['rec'] = t2c[st['rtok'].cpu().numpy()]
    return out
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {'prep': 0.0}; VCc = vision_all(S); tim['prep'] = round(time.time() - t0, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {}; LAY = {}; STK = {}
    SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
    nsched = [min(MBUD, S['spans'][k_][1]) for k_ in range(nC)]; nsec = [0] * nC
    with torch.no_grad():
        for i in qs:
            for k in range(4): LG[i][f'Q@o{k}'] = rd(cq, len(pq) - 1, SID[(i, k)])
        for name, facl, ret in VARS:
            t1 = time.time(); cache, lay, st, oscr = stream150(S, int(SIDX[v]), VCc, nsched, nsec, facl, ret); tim[f'stream_{name}'] = round(time.time() - t1, 1); LAY[name] = [d['old'] for d in lay]; STK[name] = store_chunks(S, st)   # T010
            if FIRST[0] and name == 'base' and not args.smoke: SM['w_inf_eq_sum'] = 'smoke only'   # 2026-12-23: 2 extra streams, smoke only
            if FIRST[0] and name == 'base' and args.smoke:   # window-mask check (smoke): unlimited window == raw running sum
                ref, _, _, _ = stream150(S, int(SIDX[v]), VCc, nsched, nsec, facl, 'w100000'); rsum, _, _, _ = stream150(S, int(SIDX[v]), VCc, nsched, nsec, facl, 'sum')
                SM['w_inf_eq_sum'] = bool(all(torch.equal(rsum.layers[li].keys, ref.layers[li].keys) for li in FULL)); del ref, rsum
            if FIRST[0] and name == 'base':
                ref, lay0, st0 = stream100(S, int(SIDX[v]), VCc, nsched, nsec)
                SM['stream150_base_eq_stream100'] = bool(all(torch.equal(cache.layers[li].keys, ref.layers[li].keys) and torch.equal(cache.layers[li].values, ref.layers[li].values) for li in FULL)); del ref
            for i in qs:
                for k in range(4): LG[i][f'{name}@o{k}'] = rd(cache, mp, SID[(i, k)])
            if name == 'base':
                dpr = None   # T005: no other-video read
                if FIRST[0]: SM['other_self_eq_base'] = 'off'
                if dpr is not None and os.path.exists(f'{DD}/{dpr}.pt'):
                    o_, info = read_other(cache, lay, st, S, torch.load(f'{DD}/{dpr}.pt'), qs, mp, SID); SM['other_donor'] = dpr; SM['other_n'] = info
                    for (i, key), val in o_.items(): LG[i][key] = val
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
        if FIRST[0]: SM['pass'] = bool(SM['stream150_base_eq_stream100'] and SM['C_zero_bias_eq_base'] == f'{len(qs)}/{len(qs)}' and SM['w_inf_eq_sum'] in (True, 'smoke only')); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
        if not SM.get('pass', True): sys.exit(3)   # 2026-12-23: a failed check ends the process with an error (as m161.py)
    np.savez_compressed(f'{OD}/{v}.store.tmp.npz', **{f'{n_}__{k_}': a_ for n_, d_ in STK.items() for k_, a_ in d_.items()}); os.replace(f'{OD}/{v}.store.tmp.npz', f'{OD}/{v}.store.npz')   # T010
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, mp=mp, sec=tim, old_per_layer=LAY, smoke=SM, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {n: sum(int(np.argmax(r['lg'][n + '@o0'])) == r['gt'] for r in rows) for n in ['Q'] + [x[0] for x in VARS] + (['other'] if 'other@o0' in rows[0]['lg'] else [])}, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
DON = {v: (vids[i - 1] if i > 0 else None) for i, v in enumerate(vids)}
def need_donor(dv):
    """donor file missing (preempted job, or a part's previous video done in an earlier job): re-stream that video's base only."""
    if os.path.exists(f'{DD}/{dv}.pt'): return
    V = Vid(dv, all_frames=True); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); VCc = vision_all(S)
    nsched = [min(MBUD, S['spans'][k_][1]) for k_ in range(nC)]
    with torch.no_grad(): cache, lay, st, oscr = stream150(S, int(SIDX[dv]), VCc, nsched, [0] * nC, FBASE, 'score')
    save_donor(dv, cache, lay, st, oscr, S); del cache, S; torch.cuda.empty_cache()
print('videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'):
        one(v)
if False:   # T005: no other-video read   # first video of the part: donor = second video
    v = vids[0]; need_donor(vids[1]); V = Vid(v, all_frames=True); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); mp = maxpos(S, nC - 1); VCc = vision_all(S); qs = qof(v)
    SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}; nsched = [min(MBUD, S['spans'][k_][1]) for k_ in range(nC)]
    with torch.no_grad():
        cache, lay, st, oscr = stream150(S, int(SIDX[v]), VCc, nsched, [0] * nC, FBASE, 'score')
        chk = sum(int(rd(cache, mp, SID[(i, 0)]) == json.loads(l_)['lg']['base@o0']) for i, l_ in zip(qs, [l for l in open(f'{OD}/{v}.jsonl') if '"kind": "q"' in l]))
        o_, info = read_other(cache, lay, st, S, torch.load(f'{DD}/{vids[1]}.pt'), qs, mp, SID)
    with open(f'{OD}/{v}.other.jsonl.tmp', 'w') as fo:
        for i in qs: fo.write(json.dumps(dict(kind='q', id=i, video=v, donor=vids[1], restream_base_eq=chk, lg={k_: val for (ii, k_), val in o_.items() if ii == i})) + '\n')
    os.replace(f'{OD}/{v}.other.jsonl.tmp', f'{OD}/{v}.other.jsonl')
    print(v, 'other read via re-stream, donor', vids[1], 'base re-stream equal', chk, '/', len(qs), flush=True)
if all(os.path.exists(f'{OD}/{v}.jsonl') for v in vids) and (len(vids) < 2 or os.path.exists(f'{OD}/{vids[0]}.other.jsonl')) and not args.smoke:
    for v in vids:
        if os.path.exists(f'{DD}/{v}.pt'): os.remove(f'{DD}/{v}.pt')   # donor files are temporary (about 0.3 GB each)
print('ALL_DONE163', flush=True); sys.stdout.flush(); os._exit(0)
