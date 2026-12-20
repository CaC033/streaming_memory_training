"""m177.py (ovo-177, 2026-12-20, user "这个也ok"): m174.py with the stream retention switchable (--ret score | rand, default rand) and the
two-pass reads unchanged. Random store = ovo-150/161 Brand (uniform random score drawn once when an entry leaves the recent window, same
layout, same budget, seed = r47_seed_index). Checks on the first video of a job: with --ret score as m174 (stream equals stream100);
with --ret rand the stream is run twice with the same seed (keys / values / stored tokens bitwise equal) and the stored columns are
checked against the keys recorded at encoding time of that repeat. "-inf bias vs entries removed" threshold = --maxdiff (default 1.0,
as m175.py for ovo-175). Everything else is m174.py verbatim.
ovo-174 (2026-12-18, no training, no segments; pilot): does removing the question-independent part of the question's attention on the
stored memory help by itself? Qwen3.5-9B (MEMC_MODEL, set in m174.slurm), LVBench 20-video subset (data/qsel51.json, 314 q), M = 8,192.
User 2026-12-18: of PR #14 (read-side "Q-Denoise") only the subtraction looks general; test it alone on 9B, LVBench, small set first.
Code = m161.py (ovo-161) with only: the video list (--vset sub20), one stream (base = Later-Use Memory), no other-video read, and the
reads below, all on the same cache of the same job. Formulas and constants of the two-pass read are those of PR #14's frozen mode
`bayes_kl_gated` (experiments/ovo_bench/qdenoise_opt.py at 0ee55de: compute_probe_token_stats, select_mid_depth_judge_layers,
orthogonal_denoise_attention, build_paramfree_chunk_timeline, compute_continuous_cr_scale, build_bayes_logprior_bias), re-written here
compactly; PR #14's own file is not imported (it is not on dev and was not run end to end on a GPU).
Reads per question and option order (4 cyclic orders):
  plain  = the ordinary read (m161 rd). A read-only hook records, at the judge layers (stored full-attention layers with
           (layer + 1) / n_layers in [0.35, 0.70]; 9B: 11 and 15), per KV head and stored entry: max over the question+options tokens,
           the last token, and the mean over the instruction/chat-template tokens of the attention (summed over the query heads of
           the KV head; softmax over the whole cache, float32).
  raw    = second read with an additive attention bias on the stored entries of every store layer, built from p = (max + last) / 2
           WITHOUT the subtraction: per-layer 1-s timeline (sum per second / (sqrt(count) + 1)), layers weighted by their KL from
           uniform, triangular smoothing radius 6 s; token prior pi = timeline of the token's second, normalised per KV head;
           bias = s(CR) * g * clip(log(0.95 * pi * n + 0.05), -3, 3), g = 1 - exp(-KL(pi || uniform)).
  sub    = the same with the template part removed first: r = max(0, p - lambda * template), lambda = <p, template> / |template|^2
           per KV head (the idea under test; = PR #14 `bayes_kl_gated` without its timestamp rule).
  sub_ts = sub plus PR #14's timestamp rule (times written in the question stem, parsed by regex, +- 20 s boosted): PR #14 as shipped.
           Not a candidate (it reads the question text by rule); it measures how much of PR #14's gain that rule carries. A question
           without a time in its stem gets its sub read copied.
  other  = control: the sub bias of another question of the same video, the one half-way round the video's question list (same option
           order; review 174: the next question usually asks about the same part of the video): question-specific or any peaked bias?
No hard deletion, no change to the stream or to what is stored. Saved per video for the offline evidence diagnostic (an174.py, uses
LVBench evidence spans): <video>.tl.npz with, at the original order, the raw and subtracted per-layer second sums, the token count
per second and both smoothed timelines; <video>.store.npz as m161.
Smoke checks (first video of a job): stream150(base) == stream100 bitwise; zero bias == plain; read with the hook == without;
captured weights x values == the attention output the read used (as m170); uniform timeline -> plain; one-hot timeline -> bias > 0
exactly on that second's entries; cache and DeltaNet state unchanged after all reads; question+options token prefix as expected;
added after the independent review (reviews/174_review.md): every stored column is the token the bookkeeping says (keys recorded per
token in the reference stream); a bias of -inf on the stored columns == a read with the stored entries removed (letter scores within
0.5) and differs from plain by more; the sub read differs from plain for at least one question.
Usage: python m174.py --part P --nparts N [--outdir results/r174/lvb20] [--smoke N --outdir results/r174/smoke]
Original m161 docstring follows."""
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
as donor == base read (all questions, original order).
Added 2026-12-11 after the independent review (reviews/161_review.md), before any run: a shifted self read (own store as donor, its positions
moved by 500 and its keys pre-rotated by 500, so the swap must rotate them back): same answer on all smoke questions and letter scores within
0.1; a failed smoke check exits with an error. Also written per video: <video>.store.npz (T010: the second of every entry in memory at
question time). The m156 docstring below describes the 2B layout; on 9B the layer list comes from the model config (store in 3/7/11/15). Original m156 docstring follows."""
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
import os, sys, json, time, argparse, re, math
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r177/lvb_full'); ap.add_argument('--vset', default='sub20', choices=['sub20', 'all']); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--ret', default='rand', choices=['score', 'rand']); ap.add_argument('--maxdiff', type=float, default=1.0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m100lib, m90lib
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL}); SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
VSEL = sorted(json.load(open(f'{B}/data/qsel51.json'))['videos']) if args.vset == 'sub20' else VALL; assert set(VSEL) <= set(VALL) and (args.vset != 'sub20' or len(VSEL) == 20), len(VSEL)
order = sorted(VSEL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VSEL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
NL = len(FULL); FBASE = list(m100lib.FACL)
VARS = [('base', FBASE, 'score')]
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
def stream150(S, seed, VCc, nsched, nsec, facl, ret, hook=None):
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
        if hook is not None: hook(k, cache)   # m177: same place as m100lib.stream100 (end of chunk k; its tokens are the last columns)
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
def store_chunks(S, st):
    """T010: chunk (= second) of every entry in memory when the questions are read: per full-attention layer the stored entries
    (NKV, n), and the recent window (shared by all layers). Prompt prefix not included."""
    t2c = np.full(S['spans'][-1][1], -1, dtype=np.int32)
    for k_, (a_s, b_s) in enumerate(S['spans']): t2c[a_s:b_s] = k_
    out = {f'L{li}': t2c[st['otok'][j].cpu().numpy()] for j, li in enumerate(FULL)}
    out['rec'] = t2c[st['rtok'].cpu().numpy()]
    return out
# ---- ovo-174: read-only probe of the question's attention on the stored entries, timelines, and the read-time bias (see docstring)
import torch.nn.functional as Fn
ALPHA, BMAX, RSM, DPOW, CRLO, CRHI, TSPAD, DLO, DHI = 0.05, 3.0, 6, 0.5, 1.2, 10.0, 20.0, 0.35, 0.70   # PR #14 QDenoiseConfig defaults
NLAY = len(lm.layers)
QC = {'on': False, 'st': {}, 'P': 0, 'nold': {}, 'clen': 0, 'chk': False, 'o': {}, 'err': 0.0}
def _probe(li, query, key, value, scaling):
    """PR #14 compute_probe_token_stats, one KV head at a time: attention of every suffix token on the stored entries [P, P + n_old),
    summed over the query heads of the KV head; max over question+options tokens, last token, mean over template tokens."""
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk = query.shape[1], key.shape[1]; rep = Hq // Hk
    P_, no, cl = QC['P'], QC['nold'][li], QC['clen']; assert nc >= P_ + no and 1 <= cl <= nq - 2, (nc, P_, no, cl, nq)
    sc_ = scaling if scaling is not None else query.shape[-1] ** -0.5
    i_ = torch.arange(nq, device=query.device)[:, None]; j_ = torch.arange(nk, device=query.device)[None, :]; bad = j_ > nc + i_
    mx = torch.zeros(Hk, no, device=query.device); la = torch.zeros(Hk, no, device=query.device); tm = torch.zeros(Hk, no, device=query.device)
    for h in range(Hk):   # query heads h*rep .. h*rep+rep-1 use KV head h (as repeat_interleave(rep, 1)); as m170._qcap
        s_ = torch.einsum('rqd,kd->rqk', query[0, h * rep:(h + 1) * rep].float(), key[0, h].float()) * sc_
        s_.masked_fill_(bad[None], float('-inf')); a_ = torch.softmax(s_, -1); del s_
        if QC['chk']: QC['o'].setdefault(li, []).append(torch.einsum('rqk,kd->rqd', a_, value[0, h].float()))   # (rep, nq, D)
        po = a_[:, :, P_:P_ + no].sum(0); del a_                                                              # (nq, n_old)
        mx[h] = po[:cl].max(0).values; la[h] = po[nq - 1]; tm[h] = po[cl:nq - 1].mean(0); del po
    QC['st'][li] = dict(max=mx, last=la, tmpl=tm)
_att161 = m90lib.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]   # attn150 (BIAS switch) -> m90lib.attn90
def attn174(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None); cap = QC['on'] and li in QC['nold']
    if cap: _probe(li, query, key, value, kw.get('scaling', getattr(module, 'scaling', None)))
    res = _att161(module, query, key, value, attention_mask, **kw)
    if cap and QC['chk']:   # captured weights x values == the attention output the read used (as m170)
        ao = (res[0] if isinstance(res, tuple) else res)[0].float(); mine = torch.cat(QC['o'].pop(li), 0)   # (Hq, nq, D)
        if ao.shape[0] != mine.shape[0]: ao = ao.transpose(0, 1)                                            # (nq, Hq, D) -> (Hq, nq, D)
        assert ao.shape == mine.shape, (tuple(ao.shape), tuple(mine.shape))
        QC['err'] = max(QC['err'], float((ao - mine).abs().max() / ao.abs().max().clamp_min(1e-6)))
    return res
m90lib.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn174
def judge_layers(nold):
    """PR #14 select_mid_depth_judge_layers: stored full-attention layers with 1-based relative depth in [DLO, DHI]."""
    act = [li for li in FULL if nold[li] > 0]; sel = [li for li in act if DLO <= (li + 1) / NLAY <= DHI]
    if sel or not act: return sel
    pool = act[1:] if len(act) > 1 else act; return [min(pool, key=lambda li: (abs((li + 1) / NLAY - 0.5), -li))]
def cr_scale(cr):
    lo = max(1.0, CRLO); hi = max(lo + 1e-6, CRHI)
    return 0.0 if cr <= lo else max(0.0, min(1.0, math.log(cr / lo) / math.log(hi / lo)))
def content_len(x, sid):
    """number of leading suffix tokens that are the question + options ('\\n' + qtext); the rest but the last = instruction + chat template."""
    ids = proc.tokenizer.encode('\n' + qtext(x), add_special_tokens=False); n = len(ids)
    ok = n <= len(sid) - 2 and [int(t) for t in sid[:n - 1]] == [int(t) for t in ids[:n - 1]]   # review 174: the last content token may join the next newline
    return max(1, min(n, max(1, len(sid) - 2))), ok
def timeline(stats, otok, t2c, nC, sub):
    """PR #14 build_paramfree_chunk_timeline (merge max_last_avg, no timestamp rule). sub=False skips the projection (raw arm).
    Returns the smoothed timeline (nC,), meta, and per judge layer (second sums, token count per second, second sums of the template
    part) before normalisation."""
    dist, kls, lams, cs = {}, {}, {}, {}; lognC = math.log(float(max(2, nC)))
    for li in sorted(stats):
        j = FULL.index(li); st_ = stats[li]; pc = (0.5 * (st_['max'] + st_['last'])).float().clamp_min(0.0); pt = st_['tmpl'].float().clamp_min(0.0)
        lam = ((pc * pt).sum(-1, keepdim=True) / ((pt * pt).sum(-1, keepdim=True) + 1e-12)).clamp_min(0.0)
        r = (pc - lam * pt).clamp_min(0.0) if sub else pc
        ci = t2c[otok[j]].clamp(0, nC - 1).reshape(-1); vals = r.reshape(-1)
        csum = torch.zeros(nC, dtype=torch.float32, device=DEV).scatter_add_(0, ci, vals); ccnt = torch.zeros(nC, dtype=torch.float32, device=DEV).scatter_add_(0, ci, torch.ones_like(vals))
        ctm = torch.zeros(nC, dtype=torch.float32, device=DEV).scatter_add_(0, ci, pt.reshape(-1))   # review 174: template part per second (premise check, offline)
        cscr = csum / (ccnt.pow(DPOW) + 1.0); tot = float(cscr.sum())
        if tot > 1e-12 and nC > 1:
            p = cscr / tot; nz = p > 0.0; kl = max(0.0, lognC + float((p[nz] * p[nz].log()).sum()))
        else: p = torch.full((nC,), 1.0 / float(max(1, nC)), dtype=torch.float32, device=DEV); kl = 0.0
        dist[li] = p; kls[li] = kl; lams[li] = [round(float(x_), 3) for x_ in lam.view(-1)]; cs[li] = (csum, ccnt, ctm)
    ksum = sum(kls[li] + 1e-8 for li in dist); w = {li: (kls[li] + 1e-8) / ksum for li in dist}
    ch = torch.zeros(nC, dtype=torch.float32, device=DEV)
    for li in dist: ch = ch + float(w[li]) * dist[li]
    if RSM > 0 and nC > 1:
        offs = torch.arange(-RSM, RSM + 1, dtype=torch.float32, device=DEV); kern = (1.0 - offs.abs() / float(RSM + 1)).clamp_min(0.0); kern = kern / kern.sum()
        ch = Fn.conv1d(Fn.pad(ch.view(1, 1, nC), (RSM, RSM), mode='replicate'), kern.view(1, 1, -1)).view(nC).clamp_min(0.0)
    else: ch = ch.clamp_min(0.0)
    return ch, dict(kl={li: round(kls[li], 4) for li in kls}, w={li: round(w[li], 4) for li in w}, lam=lams), cs
# PR #14's timestamp rule (qdenoise_opt.py: _TS_TOKEN, _TS_RANGE_RE, _TS_SINGLE_RE, _parse_ts_str, parse_explicit_timestamps), sub_ts arm only
_TS_TOKEN = r"(?:(?:\d{1,2}:)?\d{1,2}:\d{2})"
_TS_RANGE_RE = re.compile(rf"(?<!\d)({_TS_TOKEN})\s*(?:-|–|—|~|to)\s*({_TS_TOKEN})(?!\d)", re.IGNORECASE)
_TS_SINGLE_RE = re.compile(rf"(?<!\d)({_TS_TOKEN})(?!\d)")
def _parse_ts_str(ts):
    parts = [int(x_) for x_ in ts.strip().split(':')]
    if len(parts) == 2:
        mm, ss = parts
        return None if ss >= 60 else float(mm * 60 + ss)
    if len(parts) == 3:
        hh, mm, ss = parts
        return None if (mm >= 60 or ss >= 60) else float(hh * 3600 + mm * 60 + ss)
    return None
def parse_ts(stem, max_sec):
    if not stem: return []
    iv = []; used = []
    for m in _TS_RANGE_RE.finditer(stem):
        ta, tb = _parse_ts_str(m.group(1)), _parse_ts_str(m.group(2))
        if ta is None or tb is None: continue
        if ta > tb: ta, tb = tb, ta
        if max_sec is not None and ta > float(max_sec) + 15.0: continue
        iv.append((ta, tb)); used.append((m.start(), m.end()))
    for m in _TS_SINGLE_RE.finditer(stem):
        s_, e_ = m.start(), m.end()
        if any(cs_ <= s_ and e_ <= ce_ for cs_, ce_ in used): continue
        ta = _parse_ts_str(m.group(1))
        if ta is None: continue
        if max_sec is not None and ta > float(max_sec) + 15.0: continue
        iv.append((ta, ta))
    return iv
def ts_boost(ch, iv, nC):
    bv = max(float(ch.max()) * 1.5, 1e-4); t = torch.arange(nC, dtype=torch.float32, device=DEV); m = torch.zeros(nC, dtype=torch.bool, device=DEV)
    for ta, tb in iv: m |= (t >= float(ta) - TSPAD) & (t <= float(tb) + TSPAD)
    return torch.where(m, ch + bv, ch) if bool(m.any()) else ch
def set_bias_tl(lay, otok, t2c, nC, ch, scr):
    """PR #14 build_bayes_logprior_bias with kl_gated=True: fills BIAS (read by attn150) for every layer with stored entries."""
    BIAS.clear(); gs = []; mn = 0.0; mx = 0.0
    if scr <= 0.0: return dict(trig=False)
    for j, li in enumerate(FULL):
        no = int(otok[j].shape[1])
        if no <= 1: continue
        raw = ch[t2c[otok[j]].clamp(0, nC - 1)].float().clamp_min(0.0); rs = raw.sum(1, keepdim=True)
        pi = torch.where(rs > 1e-12, raw / rs.clamp_min(1e-12), torch.full_like(raw, 1.0 / float(no)))
        ent = -(pi * pi.clamp_min(1e-30).log()).sum(1, keepdim=True); kl = (math.log(float(no)) - ent).clamp_min(0.0); g = (1.0 - torch.exp(-kl)).clamp(0.0, 1.0)
        llr = torch.log(((1.0 - ALPHA) * (pi * float(no)) + ALPHA).clamp_min(1e-12)).clamp(min=-BMAX, max=BMAX)
        bh = (scr * g) * llr; BIAS[li] = (lay[j]['P'], bh)
        gs.append(float(g.mean())); mn = min(mn, float(bh.min())); mx = max(mx, float(bh.max()))
    return dict(trig=bool(BIAS), g=round(sum(gs) / max(1, len(gs)), 4), bmin=round(mn, 3), bmax=round(mx, 3))
ARMS = ['plain', 'raw', 'sub', 'sub_ts', 'other']
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {'prep': 0.0}; VCc = vision_all(S); tim['prep'] = round(time.time() - t0, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {}; META = {i: {} for i in qs}; Z = {}; TL = {}
    SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
    nsched = [min(MBUD, S['spans'][k_][1]) for k_ in range(nC)]; nsec = [0] * nC
    with torch.no_grad():
        t1 = time.time(); cache, lay, st, oscr = stream150(S, int(SIDX[v]), VCc, nsched, nsec, FBASE, args.ret); tim['stream_base'] = round(time.time() - t1, 1)
        STK = store_chunks(S, st); otok = st['otok']; T = S['spans'][-1][1]
        if FIRST[0]:
            TAB = {li: None for j, li in enumerate(FULL) if FBASE[j] > 0}
            def _hk(k_, c_):   # after chunk k_: its tokens are the last columns of every full-attention layer
                a_s, b_s = S['spans'][k_]
                for li in TAB:
                    kk_ = c_.layers[li].keys
                    if TAB[li] is None: TAB[li] = torch.zeros(S['spans'][-1][1], kk_.shape[1], 4, dtype=kk_.dtype, device=DEV)
                    TAB[li][a_s:b_s] = kk_[0, :, -(b_s - a_s):, :4].transpose(0, 1)
            if args.ret == 'score': ref, lay0, st0 = stream100(S, int(SIDX[v]), VCc, nsched, nsec, hook=_hk); SM['stream_ref'] = 'stream100'
            else:   # m177: same seed, same stream run again with the key-recording hook
                ref, lay0, st0, _o = stream150(S, int(SIDX[v]), VCc, nsched, nsec, FBASE, args.ret, hook=_hk); SM['stream_ref'] = 'repeat'
                SM['repeat_otok_eq'] = bool(all(torch.equal(st0['otok'][j], otok[j]) for j in range(NL)))
                SM['rand_scores_in_01'] = bool(all(oscr[j].numel() == 0 or (float(oscr[j].min()) >= 0.0 and float(oscr[j].max()) < 1.0) for j in range(NL))); del _o
            SM['stored_col_is_otok'] = bool(all(torch.equal(cache.layers[li].keys[0, h, P:P + lay[j]['old'], :4], TAB[li][otok[j][h], h]) for j, li in enumerate(FULL) if li in TAB and lay[j]['old'] > 0 for h in range(otok[j].shape[0]))
                                           and any(lay[j]['old'] > 0 for j, li in enumerate(FULL) if li in TAB)); del TAB
            SM['stream150_base_eq_stream100'] = bool(all(torch.equal(cache.layers[li].keys, ref.layers[li].keys) and torch.equal(cache.layers[li].values, ref.layers[li].values) for li in FULL)); del ref
            K0 = {li: (cache.layers[li].keys.clone(), cache.layers[li].values.clone()) for li in FULL}; L0 = lin_states(cache)
        t2c = torch.full((T,), -1, dtype=torch.long, device=DEV)
        for k_, (a_s, b_s) in enumerate(S['spans']): t2c[a_s:b_s] = k_
        nold = {li: lay[j]['old'] for j, li in enumerate(FULL)}; JL = judge_layers(nold); assert JL, nold
        for j in range(NL): assert otok[j].shape[1] == 0 or int(t2c[otok[j]].min()) >= 0   # stored entries are stream tokens (never the prefix)
        cr = float(T) / float(max(1, max(nold.values()) + lay[0]['rec'])); scr = cr_scale(cr); cok = 0
        # pass 1: plain read with the read-only probe; timelines with and without the subtraction
        t1 = time.time()
        for i in qs:
            iv = parse_ts(QALL[i]['question'], float(nC))
            for k in range(4):
                sid = SID[(i, k)]; clen, ok_ = content_len(rot(QALL[i], k), sid); cok += int(ok_)
                QC.update(on=True, st={}, P=P, nold={li: nold[li] for li in JL}, clen=clen, chk=bool(FIRST[0] and k == 0), o={})
                try: LG[i][f'plain@o{k}'] = rd(cache, mp, sid)
                finally: QC['on'] = False; QC['chk'] = False
                assert sorted(QC['st']) == JL, (sorted(QC['st']), JL)
                tr, mr, cr_ = timeline(QC['st'], otok, t2c, nC, sub=False); tsb, ms, cs_ = timeline(QC['st'], otok, t2c, nC, sub=True)
                TL[(i, k)] = dict(raw=tr, sub=tsb, ts=ts_boost(tsb, iv, nC) if iv else None)
                if k == 0:
                    Z[f'q{i}_raw'] = tr.cpu().numpy(); Z[f'q{i}_sub'] = tsb.cpu().numpy()
                    for li in JL:
                        Z[f'q{i}_L{li}_craw'] = cr_[li][0].cpu().numpy(); Z[f'q{i}_L{li}_csub'] = cs_[li][0].cpu().numpy(); Z[f'cnt_L{li}'] = cr_[li][1].cpu().numpy(); Z[f'q{i}_L{li}_ctmpl'] = cr_[li][2].cpu().numpy()
                    META[i].update(n_ts=len(iv), clen=clen, nq=len(sid), raw=mr, sub=ms)
                if FIRST[0]: SM['qcap_read_eq'] = SM.get('qcap_read_eq', 0) + int(rd(cache, mp, sid) == LG[i][f'plain@o{k}'])
                QC['st'] = {}
        tim['probe_reads'] = round(time.time() - t1, 1); t1 = time.time()
        # pass 2: reads with the bias (all on the same cache; BIAS cleared after every read)
        for n_, i in enumerate(qs):
            io = qs[(n_ + max(1, len(qs) // 2)) % len(qs)]; META[i]['other_id'] = io   # review 174: not the next question (same part of the video)
            for k in range(4):
                arms = [('raw', TL[(i, k)]['raw']), ('sub', TL[(i, k)]['sub']), ('sub_ts', TL[(i, k)]['ts'])] + ([('other', TL[(io, k)]['sub'])] if len(qs) > 1 else [])
                for arm, tl in arms:
                    if tl is None: LG[i][f'{arm}@o{k}'] = LG[i][f'sub@o{k}']; continue   # no time in the stem: the sub read
                    info = set_bias_tl(lay, otok, t2c, nC, tl, scr)
                    try: LG[i][f'{arm}@o{k}'] = rd(cache, mp, SID[(i, k)])
                    finally: BIAS.clear()
                    if k == 0: META[i][f'{arm}_bias'] = info
        tim['bias_reads'] = round(time.time() - t1, 1)
        if FIRST[0]:
            nq_ = len(qs)
            set_bias(lay, oscr, zero=True); eq = sum(int(rd(cache, mp, SID[(i, 0)]) == LG[i]['plain@o0']) for i in qs); BIAS.clear(); SM['C_zero_bias_eq_base'] = f'{eq}/{nq_}'
            iu = set_bias_tl(lay, otok, t2c, nC, torch.ones(nC, dtype=torch.float32, device=DEV), scr); SM['uniform_bias_absmax'] = max(abs(iu.get('bmin', 0.0)), abs(iu.get('bmax', 0.0)))
            eq = sum(int(rd(cache, mp, SID[(i, 0)]) == LG[i]['plain@o0']) for i in qs); BIAS.clear(); SM['uniform_tl_eq_base'] = f'{eq}/{nq_}'
            j0 = [j for j in range(NL) if otok[j].shape[1] > 1][0]; c0 = int(t2c[otok[j0][0, otok[j0].shape[1] // 2]]); oh = torch.zeros(nC, dtype=torch.float32, device=DEV); oh[c0] = 1.0
            set_bias_tl(lay, otok, t2c, nC, oh, scr)
            SM['onehot_bias_cols_ok'] = bool(scr > 0 and len(BIAS) == sum(1 for j in range(NL) if otok[j].shape[1] > 1) and all(BIAS[li][0] == P and BIAS[li][1].shape == otok[j].shape and bool(((BIAS[li][1] > 0) == (t2c[otok[j]] == c0)).all()) and (j != j0 or bool((BIAS[li][1] > 0).any())) for j, li in enumerate(FULL) if li in BIAS)); BIAS.clear()
            BIAS.clear()
            for j, li in enumerate(FULL):
                if lay[j]['old'] > 0: BIAS[li] = (lay[j]['P'], torch.full((NKVH['n'], lay[j]['old']), float('-inf'), device=DEV))
            try: r_inf = {i: rd(cache, mp, SID[(i, 0)]) for i in qs}
            finally: BIAS.clear()
            okv = kv_of(cache); set_kv(cache, masked_kv(cache, lay))
            try: r_msk = {i: rd(cache, mp, SID[(i, 0)]) for i in qs}
            finally: set_kv(cache, okv)
            SM['inf_bias_vs_removed_maxdiff'] = float(max(np.max(np.abs(np.asarray(r_inf[i], float) - np.asarray(r_msk[i], float))) for i in qs))
            SM['inf_bias_vs_removed_same_answer'] = f"{sum(int(np.argmax(r_inf[i]) == np.argmax(r_msk[i])) for i in qs)}/{nq_}"
            SM['inf_bias_vs_plain_maxdiff'] = float(max(np.max(np.abs(np.asarray(r_inf[i], float) - np.asarray(LG[i]['plain@o0'], float))) for i in qs))
            SM['sub_differs_from_plain'] = int(sum(int(LG[i]['sub@o0'] != LG[i]['plain@o0']) for i in qs))
            L1 = lin_states(cache)
            SM['cache_unchanged'] = bool(all(torch.equal(cache.layers[li].keys, K0[li][0]) and torch.equal(cache.layers[li].values, K0[li][1]) for li in FULL) and all(torch.equal(L1[i_][0], L0[i_][0]) and torch.equal(L1[i_][1], L0[i_][1]) for i_ in L0)); del K0, L0, L1
            SM['qcap_read_eq'] = f"{SM['qcap_read_eq']}/{4 * nq_}"; SM['out_maxrel'] = QC['err']; SM['content_prefix_ok'] = f'{cok}/{4 * nq_}'; SM['judge_layers'] = JL; SM['cr'] = round(cr, 2); SM['cr_scale'] = round(scr, 4)
            SM['pass'] = bool(SM['stream150_base_eq_stream100'] and SM['C_zero_bias_eq_base'] == f'{nq_}/{nq_}' and SM['uniform_tl_eq_base'] == f'{nq_}/{nq_}' and SM['uniform_bias_absmax'] < 1e-4
                              and SM['onehot_bias_cols_ok'] and SM['cache_unchanged'] and SM['qcap_read_eq'] == f'{4 * nq_}/{4 * nq_}' and SM['out_maxrel'] < 2e-2 and SM['content_prefix_ok'] == f'{4 * nq_}/{4 * nq_}'
                              and SM['stored_col_is_otok'] and SM['inf_bias_vs_removed_maxdiff'] <= args.maxdiff and SM.get('repeat_otok_eq', True) and SM.get('rand_scores_in_01', True) and SM['inf_bias_vs_plain_maxdiff'] > SM['inf_bias_vs_removed_maxdiff'] and SM['sub_differs_from_plain'] >= 1)
            print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
            if not SM['pass']: sys.exit(3)   # a failed check ends the job with an error
        del cache, oscr; torch.cuda.empty_cache()
    np.savez_compressed(f'{OD}/{v}.store.tmp.npz', **STK); os.replace(f'{OD}/{v}.store.tmp.npz', f'{OD}/{v}.store.npz')
    np.savez_compressed(f'{OD}/{v}.tl.tmp.npz', **Z); os.replace(f'{OD}/{v}.tl.tmp.npz', f'{OD}/{v}.tl.npz')
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, realtime=QALL[i]['realtime'], ev_a=QALL[i].get('ev_a'), ev_b=QALL[i].get('ev_b'), lg=LG[i], meta=META[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, T=T, mp=mp, sec=tim, old_per_layer=[d['old'] for d in lay], rec=lay[0]['rec'], judge_layers=JL, cr=round(cr, 2), cr_scale=round(scr, 4), ret=args.ret, maxdiff=args.maxdiff, content_prefix_ok=f'{cok}/{4 * len(qs)}', smoke=SM,
                model=os.environ.get('MEMC_MODEL', ''), gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'judge', JL, 'cr', round(cr, 1), 'right_o0', {n: sum(int(np.argmax(r['lg'][n + '@o0'])) == r['gt'] for r in rows) for n in ARMS if n + '@o0' in rows[0]['lg']}, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, 'judge depth window', DLO, DHI, 'layers', NLAY, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE177', flush=True); sys.stdout.flush(); os._exit(0)
