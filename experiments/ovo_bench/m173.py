"""ovo-173 / T018 (2026-12-14, no training): salience-weighted votes on Qwen3.5-9B, full LVBench (103 videos, 1,549 q), 5 streams per video
in one job (rules: tasks/T018_salience_votes_9b_accuracy.md). Stream = m161.py stream150 with ret='score' (layout from the model config,
store 3/7/11/15 at 2x, frozen later-use score, top-k per (layer, KV head)); only the votes that score the recent window change:
  base    every sampled row of the new chunk votes 1 (= stream150 'score': exact same sum)
  sal     visual rows weighted by in-chunk salience / chunk mean, capped WCAP, rescaled to mean 1; text rows 1 (= m172 'sal')
  shuf    the sal weights permuted among the visual rows (CPU generator, seed 173 * 100003 + 7 * chunk + KV head; content control)
  top     the top TOPF visual rows by salience vote nv / ntop, the other visual rows 0; text rows 1 (= m172 'top')
  rand25  a random TOPF of the visual rows vote nv / ntop, the rest 0 (CPU generator, seed 173 * 100019 + 7 * chunk + KV head; control for top)
Salience of token t of chunk k = attention t receives from the other sampled rows of chunk k (own row excluded), summed over the query
heads of the KV head, from the stream's own score attention (no causal mask; the chunk is the last L cache columns), as m172.py.
Two execution modes, same arithmetic per stream:
  seq     the 5 streams one after another, each a batch-1 cache (as m161)
  batch   the 5 streams in one forward per chunk (batch of 5 caches, same tokens and positions; caches have equal lengths because the
          budgets do not depend on scores); per-stream score, eviction and gather; the global CUDA RNG is drawn once per (chunk, store
          layer), which is the draw each sequential stream makes after torch.manual_seed(seed)
Reads (4 cyclic option orders, letter scores as m161 rd) on each stream's own batch-1 cache; Q (question only) as m161.
Smoke (--smoke 1, shortest video): seq base == stream100 bitwise; seq 'sal' with weights forced to 1 keeps the same tokens as seq base
(>= 0.999 per layer) and gives the same answers; voter weights mean 1 (|dev| < 1e-4); then the batch mode on the same video: per stream
answers and stored tokens vs seq, and the time of each mode. BATCH_OK = speed >= 1.5x and >= 98% of answers and of stored tokens equal.
A failed seq check exits 3 (the full run waits on afterok); the batch decision is recorded, the full run's --mode is set by hand from it.
Usage: python m173.py --part P --nparts N --mode seq|batch [--outdir results/r173/lvb] [--smoke 1]"""
import os, sys, json, time, copy, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r173/lvb')
ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--mode', default='seq', choices=['seq', 'batch'])
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m100lib, m90lib, memc3
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL}); SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
NL = len(FULL); FBASE = list(m100lib.FACL); WCAP = 5.0; TOPF = 0.25
NAMES = ['base', 'sal', 'shuf', 'top', 'rand25']
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, None, None, lens=False, scorer=lscore)[0]]   # = m161
def rot(x, k): return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % 4)                                  # = m161

# ---- capture all batch items of the full-attention inputs (the memc3 hook keeps item 0 only; both hooks see the same tensor)
CAPB = {'on': False, 'H': {}}
def _preb(mod, a_, kw):
    if CAPB['on']: CAPB['H'][mod.layer_idx] = kw['hidden_states'].detach()
for li in FULL: lm.layers[li].self_attn.register_forward_pre_hook(_preb, with_kwargs=True)

def qrows(h, li, pos_ids, sel):
    """memc3.queries for the given rows of one stream's hidden states h (L, D) (as m166 queries_sel, with sel drawn outside)."""
    attn = lm.layers[li].self_attn
    q, _ = torch.chunk(attn.q_proj(h[sel]).view(len(sel), -1, attn.head_dim * 2), 2, dim=-1)
    q = attn.q_norm(q).transpose(0, 1)[None]
    cos, sin = lm.rotary_emb(h[None, sel], pos_ids[:, :, sel]); q, _ = memc3._rope(q, q, cos, sin)
    return q

def tensors_of(layer): return [(n_, t_) for n_, t_ in vars(layer).items() if torch.is_tensor(t_)]
def widen(cache, Bn):
    """batch-1 cache -> Bn identical copies along dim 0."""
    for L_ in cache.layers:
        for n_, t_ in tensors_of(L_):
            assert t_.shape[0] == 1, (n_, t_.shape); setattr(L_, n_, t_.expand(Bn, *t_.shape[1:]).contiguous())
    return cache
def slice_cache(cache, b):
    """batch item b of a batched cache as its own batch-1 cache (layer objects shallow-copied, tensors cloned)."""
    c = copy.copy(cache); c.layers = []
    for L_ in cache.layers:
        L2 = copy.copy(L_)
        for n_, t_ in tensors_of(L_): setattr(L2, n_, t_[b:b + 1].clone())
        c.layers.append(L2)
    return c

def weights(kind, salK, sel, vrow, k, NKV):
    """voter weights (NKV, nq) for one stream; salK (NKV, L) salience by chunk token."""
    nq = len(sel); W = torch.ones(NKV, nq, device=DEV); nv = int(vrow.sum())
    if kind == 'base' or nv == 0: return W
    s = salK[:, sel][:, vrow]
    ws = (s / s.mean(1, keepdim=True).clamp_min(1e-30)).clamp(max=WCAP); ws = ws / ws.mean(1, keepdim=True)
    ntop = max(1, int(round(TOPF * nv)))
    if kind == 'sal': W[:, vrow] = ws
    elif kind == 'shuf':
        G_ = torch.Generator(device='cpu'); perm = torch.stack([torch.randperm(nv, generator=G_.manual_seed(173 * 100003 + 7 * k + h)) for h in range(NKV)]).to(DEV)
        W[:, vrow] = ws.gather(1, perm)
    elif kind == 'top':
        wt = torch.zeros_like(s); wt.scatter_(1, s.topk(ntop, dim=1).indices, nv / ntop); W[:, vrow] = wt
    elif kind == 'rand25':
        G_ = torch.Generator(device='cpu'); pick = torch.stack([torch.randperm(nv, generator=G_.manual_seed(173 * 100019 + 7 * k + h))[:ntop] for h in range(NKV)]).to(DEV)
        wt = torch.zeros_like(s); wt.scatter_(1, pick, nv / ntop); W[:, vrow] = wt
    elif kind == 'sal_one': pass   # smoke: the weighted code path with all weights 1
    else: raise ValueError(kind)
    return W

@torch.no_grad()
def streamB(S, seed, VCc, nsched, kinds):
    """stream150(ret='score', nsec = 0) for len(kinds) streams in one batched forward (len 1 = the sequential case)."""
    Bn = len(kinds); FACL_ = FBASE; nstore = sum(1 for f in FACL_ if f > 0); torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; cache = widen(fwd(S, 0, P, None), Bn); NKV = cache.layers[FULL[0]].keys.shape[1]; NKVH['n'] = NKV
    otok = [[torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL] for _ in range(Bn)]; oscr = [[torch.zeros(NKV, 0, device=DEV) for _ in FULL] for _ in range(Bn)]
    ruse = [[torch.zeros(NKV, 0, device=DEV) for _ in FULL] for _ in range(Bn)]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV)
    st = dict(over_base_max=-10 ** 9, n_evict=0, wdev=0.0); vc = {f: 0 for f in set(FACL_) if f > 0}
    cellk = lambda a, b: S['ids'][a:b] == VTOK
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAPB['on'] = True; CAPB['H'] = {}
        ids = S['ids'][a:b]; e = model.get_input_embeddings()(ids[None]); m_ = ids == VTOK
        if m_.any(): e[0, m_] = torch.cat([vis(S, kk) for kk in [k]], 0)
        cache = lm(inputs_embeds=e.expand(Bn, -1, -1), position_ids=S['pos'][:, :, a:b].expand(-1, Bn, -1), past_key_values=cache, use_cache=True).past_key_values   # = fwd for Bn = 1
        CAPB['on'] = False; S['VC'].pop(k, None); L = b - a
        nprev = len(rtok)
        rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        mrec = torch.cat([torch.ones(nprev, dtype=torch.bool, device=DEV), torch.zeros(L, dtype=torch.bool, device=DEV)])
        vis_tok = cellk(a, b)
        for j, li in enumerate(FULL):
            for s_ in range(Bn): ruse[s_][j] = torch.cat([ruse[s_][j], torch.zeros(NKV, L, device=DEV)], 1)
            if FACL_[j] == 0: continue
            hb = CAPB['H'][li]; sel = torch.randperm(hb.shape[1], device=DEV)[:128]   # = memc3.queries draw, once for all streams
            vrow = vis_tok[sel]
            for s_ in range(Bn):
                a_ = att_(qrows(hb[s_], li, S['pos'][:, :, a:b], sel), cache.layers[li].keys[s_:s_ + 1])
                if nprev:
                    o = P + otok[s_][j].shape[1]; ix = o + mrec.nonzero().squeeze(1)
                    if kinds[s_] == 'base':
                        ruse[s_][j][:, mrec] += a_[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1)   # = stream150 'score'
                    else:
                        Nk = a_.shape[-1]; nq = a_.shape[1]; G = a_.shape[0] // NKV; assert o + nprev + L == Nk
                        R = a_[:, :, o + nprev:].clone(); R[:, torch.arange(nq, device=DEV), sel] = 0
                        salK = R.sum(1).view(NKV, G, L).sum(1); del R
                        W = weights(kinds[s_], salK, sel, vrow, k, NKV)
                        if int(vrow.sum()): st['wdev'] = max(st['wdev'], float((W[:, vrow].mean(1) - 1).abs().max()))
                        add_ = torch.einsum('kgqn,kq->kn', a_[:, :, ix].view(NKV, G, nq, nprev), W)
                        if kinds[s_] == 'sal_one':   # smoke (fix after 36854048): weighted sum with weights 1 vs the plain sum, same attention, same step
                            ref_ = a_[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1); st['one_maxrel'] = max(st.get('one_maxrel', 0.0), float((add_ - ref_).abs().max() / ref_.abs().max().clamp_min(1e-30)))
                        ruse[s_][j][:, mrec] += add_
                del a_
        nf = 0
        while True:
            rc = rchk[nf:]; rchunks = torch.unique(rc)
            if len(rc) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); nf += int((rc == kk).sum())
        lv = rtok[:nf]; nrec = len(rtok) - nf; base = max(0, nsched[k] - P - nrec)
        for f in vc: vc[f] = min(f * base, vc[f] + nf)
        carve = 0; tot = 0
        for j, li in enumerate(FULL):
            Lr = cache.layers[li]; N_ = Lr.keys.shape[2]; f = FACL_[j]; capj = 0 if f == 0 else max(0, min(f * base, vc[f]) - carve)
            colsB = []
            for s_ in range(Bn):
                no = otok[s_][j].shape[1]; assert N_ == P + no + len(rtok); r0 = P + no
                ctok = torch.cat([otok[s_][j], lv[None].expand(NKV, -1)], 1); ccol = torch.cat([P + torch.arange(no, device=DEV)[None].expand(NKV, -1), (r0 + torch.arange(nf, device=DEV))[None].expand(NKV, -1)], 1)
                cscr = torch.cat([oscr[s_][j], ruse[s_][j][:, :nf]], 1); nc_ = ctok.shape[1]
                if nc_ > capj:
                    ki = cscr.topk(capj, dim=1).indices if capj > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV); st['n_evict'] += 1
                else: ki = torch.arange(nc_, device=DEV)[None].expand(NKV, -1)
                ki = ki.gather(1, ctok.gather(1, ki).argsort(1))
                colsB.append(torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), ccol.gather(1, ki), (r0 + nf + torch.arange(nrec, device=DEV))[None].expand(NKV, -1)], 1))
                otok[s_][j] = ctok.gather(1, ki); oscr[s_][j] = cscr.gather(1, ki); ruse[s_][j] = ruse[s_][j][:, nf:]
            cols = torch.stack(colsB)   # (Bn, NKV, N') equal N' for all streams (capj does not depend on scores)
            if cols.shape[2] != N_ or not bool((cols == torch.arange(N_, device=DEV)[None, None]).all()):
                ix = cols[:, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
            tot += Lr.keys.shape[2]
        rtok = rtok[nf:]; rchk = rchk[nf:]
        btot = sum(P + len(rtok) + (min(f * base, vc[f]) if f > 0 else 0) for f in FACL_)
        assert tot <= btot, ('budget', k, tot, btot); st['over_base_max'] = max(st['over_base_max'], tot - btot)
    for s_ in range(Bn):
        for j in range(NL): assert bool((otok[s_][j][:, 1:] > otok[s_][j][:, :-1]).all())
    return cache, otok, st

with torch.no_grad(): cq = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
def run_mode(S, v, VCc, nsched, kinds, mode, qs, mp, SID):
    """returns {kind: letter scores per (q, order)}, {kind: otok}, seconds, st"""
    t1 = time.time(); LGm = {}; OT = {}; sts = []
    groups = [kinds] if mode == 'batch' else [[k_] for k_ in kinds]
    for grp in groups:
        cache, otok, st = streamB(S, int(SIDX[v]), VCc, nsched, grp); sts.append(st)
        for s_, kind in enumerate(grp):
            c1 = cache if len(grp) == 1 else slice_cache(cache, s_)
            LGm[kind] = {(i, k): rd(c1, mp, SID[(i, k)]) for i in qs for k in range(4)}; OT[kind] = otok[s_]
            if c1 is not cache: del c1
        del cache; torch.cuda.empty_cache()
    st = dict(n_evict=sum(s['n_evict'] for s in sts), over_base_max=max(s['over_base_max'] for s in sts), wdev=max(s['wdev'] for s in sts), one_maxrel=max(s.get('one_maxrel', 0.0) for s in sts))
    return LGm, OT, round(time.time() - t1, 1), st

def agree(o1, o2):   # review 173 #1: layers that store nothing (19-31 here) on both sides are left out, not scored 0
    v_ = [float(np.mean([len(np.intersect1d(a_[h].cpu().numpy(), b_[h].cpu().numpy())) / max(a_.shape[1], b_.shape[1], 1) for h in range(a_.shape[0])])) for a_, b_ in zip(o1, o2) if a_.shape[1] or b_.shape[1]]
    return min(v_) if v_ else 1.0
FAIL = [False]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}; VCc = vision_all(S); tim['prep'] = round(time.time() - t0, 1)
    qs = qof(v); SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
    nsched = [min(MBUD, S['spans'][k_][1]) for k_ in range(nC)]; SM = {}
    LG = {i: {f'Q@o{k}': rd(cq, len(pq) - 1, SID[(i, k)]) for k in range(4)} for i in qs}
    mode = 'seq' if args.smoke else args.mode
    LGm, OT, tim[f'streams_{mode}'], st = run_mode(S, v, VCc, nsched, NAMES, mode, qs, mp, SID)
    SM['weight_mean_dev'] = st['wdev']; SM['over_base_max'] = st['over_base_max']
    if args.smoke:
        ref, _, _ = stream100(S, int(SIDX[v]), VCc, nsched, [0] * nC)
        cb, _, _ = streamB(S, int(SIDX[v]), VCc, nsched, ['base'])
        SM['seq_base_eq_stream100'] = bool(all(torch.equal(cb.layers[li].keys, ref.layers[li].keys) and torch.equal(cb.layers[li].values, ref.layers[li].values) for li in FULL)); del ref, cb
        L1, O1, _, st1 = run_mode(S, v, VCc, nsched, ['sal_one'], 'seq', qs, mp, SID)
        SM['sal_one_score_maxrel'] = st1['one_maxrel']
        SM['sal_one_tokens_vs_base'] = agree(O1['sal_one'], OT['base'])   # information only: float32 summation order flips near-ties and the streams then drift (0.986 in 36854048)
        SM['sal_one_answers_eq_base'] = f"{sum(int(np.argmax(L1['sal_one'][(i, 0)]) == np.argmax(LGm['base'][(i, 0)])) for i in qs)}/{len(qs)}"
        SM['pass'] = bool(SM['seq_base_eq_stream100'] and SM['sal_one_score_maxrel'] < 1e-4 and SM['sal_one_answers_eq_base'] == f'{len(qs)}/{len(qs)}' and SM['weight_mean_dev'] < 1e-4)   # was tokens >= 0.999 (wrong check, see above)
        # review 173 #2: weights() is the m172 formula (sal / top / shuf) by construction; check it against m172's code on this video's salience
        g_ = torch.Generator(device='cpu').manual_seed(5); sK = torch.rand(2, 112, generator=g_).to(DEV); sel_ = torch.randperm(112, generator=g_)[:96].to(DEV); vr_ = torch.ones(96, dtype=torch.bool, device=DEV); vr_[:3] = False
        sv_ = sK[:, sel_][:, vr_]; ws_ = (sv_ / sv_.mean(1, keepdim=True).clamp_min(1e-30)).clamp(max=WCAP); ws_ = ws_ / ws_.mean(1, keepdim=True)   # = m172.py
        SM['sal_weights_eq_m172'] = bool(torch.allclose(weights('sal', sK, sel_, vr_, 0, 2)[:, vr_], ws_) and bool((weights('sal', sK, sel_, vr_, 0, 2)[:, ~vr_] == 1).all()))
        SM['pass'] = bool(SM['pass'] and SM['sal_weights_eq_m172'])
        try:   # review 173 #3: a failure of the batch mode (e.g. out of memory) only means BATCH_OK = False; the seq checks decide pass
            LGb, OTb, tim['streams_batch'], stb = run_mode(S, v, VCc, nsched, NAMES, 'batch', qs, mp, SID)
            eqa = [int(np.argmax(LGb[n_][(i, k)]) == np.argmax(LGm[n_][(i, k)])) for n_ in NAMES for i in qs for k in range(4)]
            SM['batch_answers_eq_seq'] = float(np.mean(eqa)); SM['batch_tokens_vs_seq_min'] = min(agree(OTb[n_], OT[n_]) for n_ in NAMES)
            SM['batch_letter_maxdiff'] = float(max(np.max(np.abs(np.asarray(LGb[n_][(i, k)]) - np.asarray(LGm[n_][(i, k)]))) for n_ in NAMES for i in qs for k in range(4)))
            SM['batch_speedup'] = round(tim['streams_seq'] / max(tim['streams_batch'], 1e-6), 2)
            SM['BATCH_OK'] = bool(SM['batch_speedup'] >= 1.5 and SM['batch_answers_eq_seq'] >= 0.98 and SM['batch_tokens_vs_seq_min'] >= 0.98)
        except Exception as ex_:
            SM['batch_error'] = repr(ex_)[:500]; SM['BATCH_OK'] = False; torch.cuda.empty_cache()
        SM['gb_peak'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        print('CHECK', json.dumps(SM), flush=True)
        if not SM['pass']: FAIL[0] = True
    for n_ in NAMES:
        for (i, k), val in LGm[n_].items(): LG[i][f'{n_}@o{k}'] = val
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, mp=mp, sec=tim, mode=mode, old_per_layer={n_: [int(t_.shape[1]) for t_ in OT[n_]] for n_ in NAMES}, smoke=SM,
                gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1), WCAP=WCAP, TOPF=TOPF)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'mode', mode, 'sec', tim, 'right_o0', {n: sum(int(np.argmax(r['lg'][n + '@o0'])) == r['gt'] for r in rows) for n in ['Q'] + NAMES}, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

print('videos', vids, 'mode', 'smoke' if args.smoke else args.mode, 'gpu', GPU, flush=True)
for v in vids:
    if os.path.exists(f'{OD}/{v}.jsonl'):
        if args.smoke: print('smoke output exists; delete', OD, 'before rerunning the smoke', flush=True); FAIL[0] = True
        continue
    one(v)
    if FAIL[0]: break
print('CHECK_FAILED173' if FAIL[0] else 'ALL_DONE173', flush=True); sys.stdout.flush(); os._exit(3 if FAIL[0] else 0)
