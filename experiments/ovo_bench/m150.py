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
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r150/lvb'); ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--qdenoise', action='store_true', help='Opt-in read-side mid-depth differential Q-Denoise + causal CR gate (default off)')
ap.add_argument('--qdenoise-mode', choices=('hard', 'soft', 'bayes_kl_gated', 'bayes_logprior'), default='hard', help='Read-side Q-Denoise mode: hard (Top-k gather), soft (3-tier bias), bayes_kl_gated (zero-tuning KL-gated log-prior), bayes_logprior')
ap.add_argument('--qdenoise-keep-ratio', type=float, default=0.10, help='Fraction of stored old-memory tokens retained per KV head in Stage B (hard mode)')
ap.add_argument('--qdenoise-min-cr', type=float, default=10.0, help='Causal online compression-ratio gate CR=L_stream/(L_old+L_rec) for hard/soft modes; 0 disables')
ap.add_argument('--qdenoise-min-old', type=int, default=2048, help='Minimum stored old-memory length required to trigger hard/soft Q-Denoise')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m100lib, m90lib
from qdenoise_opt import QDenoiseConfig, QDenoiseProbeController, build_tok2chunk_table, compute_content_len, read_with_qdenoise
QD_CFG = QDenoiseConfig(enabled=args.qdenoise, mode=args.qdenoise_mode, keep_ratio=args.qdenoise_keep_ratio, min_cr_trigger=args.qdenoise_min_cr, min_old_trigger=args.qdenoise_min_old)
QD_PROBE = QDenoiseProbeController()
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL}); SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
NL = len(FULL); FBASE = list(m100lib.FACL)
VARS = [('base', FBASE, 'score'), ('A1', [1] * NL, 'score'), ('A2', [0] * (NL // 2) + [2] * (NL - NL // 2), 'score'), ('Brand', FBASE, 'rand'), ('Brec', FBASE, 'recent')]
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, None, None, lens=False, scorer=lscore)[0]]
def rot(x, k): return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % 4)
@torch.no_grad()
def stream150(S, seed, VCc, nsched, nsec, facl, ret, meta_out=None):
    """m100lib.stream100 verbatim (hook/track removed) + ret switch on the score of entries leaving the recent window; returns oscr too."""
    FACL_ = facl; nstore = sum(1 for f in FACL_ if f > 0); torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; cache = fwd(S, 0, P, None); NKV = cache.layers[FULL[0]].keys.shape[1]; NKVH['n'] = NKV
    otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    st = dict(over_base_max=-10 ** 9, n_evict=0); vc = {f: 0 for f in set(FACL_) if f > 0}
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        nprev = len(rtok)
        rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        mrec = torch.cat([torch.ones(nprev, dtype=torch.bool, device=DEV), torch.zeros(L, dtype=torch.bool, device=DEV)])
        H = CAP['H']
        for j, li in enumerate(FULL):
            ruse[j] = torch.cat([ruse[j], torch.zeros(NKV, L, device=DEV)], 1)
            if FACL_[j] == 0: continue
            a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=128), cache.layers[li].keys)
            if nprev:
                o = P + otok[j].shape[1]; ix = o + mrec.nonzero().squeeze(1)
                ruse[j][:, mrec] += a_[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1)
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
        for j, li in enumerate(FULL):
            Lr = cache.layers[li]; no = otok[j].shape[1]; N_ = Lr.keys.shape[2]; assert N_ == P + no + len(rtok)
            r0 = P + no
            ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1); ccol = torch.cat([P + torch.arange(no, device=DEV)[None].expand(NKV, -1), (r0 + torch.arange(nf, device=DEV))[None].expand(NKV, -1)], 1)
            cscr = torch.cat([oscr[j], newsc[j]], 1)
            f = FACL_[j]; capj = 0 if f == 0 else max(0, min(f * base, vc[f]) - carve); nc_ = ctok.shape[1]
            if nc_ > capj:
                ki = cscr.topk(capj, dim=1).indices if capj > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV); st['n_evict'] += 1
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
    if meta_out is not None: meta_out.update(P=P, otok=otok, oscr=oscr, rtok=rtok, n_rec=len(rtok), total_seq_len=int(S['spans'][-1][1]))
    return cache, lay, st, oscr
# ---- C: per-head read-time bias on the stored columns of each store layer
BIAS = {}
_att90 = m90lib.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn150(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if QD_PROBE.active and li in FULL:
        return QD_PROBE.handle_attention(module, query, key, value, m90lib.m78lib._sdpa, scaling=kw.get('scaling', getattr(module, 'scaling', None)))
    if m90lib.TRN['on'] and QD_PROBE.has_bias(li):
        m90lib.TRN['calls'] += 1
        return QD_PROBE.handle_bias_attention(module, query, key, value, m90lib.m78lib._sdpa, scaling=kw.get('scaling', getattr(module, 'scaling', None)))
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
        for name, facl, ret in VARS:
            t1 = time.time(); stream_meta = {} if (QD_CFG.enabled and name == 'base') else None
            cache, lay, st, oscr = stream150(S, int(SIDX[v]), VCc, nsched, nsec, facl, ret, meta_out=stream_meta); tim[f'stream_{name}'] = round(time.time() - t1, 1); LAY[name] = [d['old'] for d in lay]
            if FIRST[0] and name == 'base':
                ref, lay0, st0 = stream100(S, int(SIDX[v]), VCc, nsched, nsec)
                SM['stream150_base_eq_stream100'] = bool(all(torch.equal(cache.layers[li].keys, ref.layers[li].keys) and torch.equal(cache.layers[li].values, ref.layers[li].values) for li in FULL)); del ref
            for i in qs:
                for k in range(4): LG[i][f'{name}@o{k}'] = rd(cache, mp, SID[(i, k)])
            if name == 'base':
                if FIRST[0]:
                    set_bias(lay, oscr, zero=True); eq = sum(int(rd(cache, mp, SID[(i, 0)]) == LG[i]['base@o0']) for i in qs); BIAS.clear(); SM['C_zero_bias_eq_base'] = f'{eq}/{len(qs)}'
                set_bias(lay, oscr)
                try:
                    for i in qs:
                        for k in range(4): LG[i][f'C@o{k}'] = rd(cache, mp, SID[(i, k)])
                finally: BIAS.clear()
                if QD_CFG.enabled:
                    t2c = build_tok2chunk_table(S['spans'], stream_meta['total_seq_len'], DEV)
                    for i in qs:
                        for k in range(4):
                            qx = rot(QALL[i], k); sid_ik = SID[(i, k)]
                            clen_ik = compute_content_len(proc.tokenizer, '\n' + qtext(qx), len(sid_ik))
                            LG[i][f'qdenoise@o{k}'] = read_with_qdenoise(
                                QD_CFG, QD_PROBE, lm, EMB, cache, mp, sid_ik, clen_ik,
                                FULL, lay, stream_meta['otok'], stream_meta['oscr'], t2c, nC,
                                stream_meta['total_seq_len'], kv_of, set_kv, lin_states, set_lin, rd,
                                question_stem=qx['question'], num_hidden_layers=len(lm.layers),
                            )
            del cache, oscr; torch.cuda.empty_cache()
        if FIRST[0]: SM['pass'] = bool(SM['stream150_base_eq_stream100'] and SM['C_zero_bias_eq_base'] == f'{len(qs)}/{len(qs)}'); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, mp=mp, sec=tim, old_per_layer=LAY, smoke=SM, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {n: sum(int(np.argmax(r['lg'][n + '@o0'])) == r['gt'] for r in rows) for n in ['Q', 'C'] + [x[0] for x in VARS] + (['qdenoise'] if QD_CFG.enabled else [])}, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE150', flush=True); sys.stdout.flush(); os._exit(0)
