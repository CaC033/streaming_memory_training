"""ovo-172 / T017 (2026-12-13, no training, no questions): salience-weighted votes for the later-use score, Qwen3.5-2B (MEMC_MODEL),
the 20 LVBench videos of the T009 log (m166.py: same picks, same seeds). Rules: tasks/T017_scoring_variants_replay.md.
Code = m166.py stream166 with its logging replaced (read-only: no draw from the global RNG, no tensor the stream uses is changed; the
stored entries must equal m100lib.stream100 bit for bit, smoke check). The score attention a_ (the sampled queries of chunk k over all
cached keys, plain softmax without a causal mask, exactly the stream's own) already holds the attention among the tokens of chunk k.
Per store layer, KV head and chunk k:
  sal[t]  in-chunk salience of token t of chunk k = attention t receives from the other sampled rows of chunk k (its own row excluded),
          summed over the query heads of the KV head
  voter weight per sampled row (text rows 1; visual rows have mean 1 over the chunk's visual rows):
    one   1 everywhere (check: UW_one must equal U)
    sal   sal / mean over visual rows, capped at WCAP, rescaled to mean 1
    top   the top TOPF visual rows by sal get nv / ntop, the other visual rows 0
    shuf  the sal weights permuted among the visual rows (own CPU generator, seed 172 * 100003 + 7 * chunk + KV head, same for every layer; content control)
    cell  mean sal of the same frame cell over chunks 0..k-1 of this unit, rescaled to mean 1 (1 where the cell has no history; position control)
  UW_<name>[t] = sum over the chunks during which t sits in the recent window of sum_rows weight(row) * attention(row -> t),
          i.e. U with weighted votes (U itself = UW_one up to summation order)
Saved per token: cell, arr, ext; per store layer: U, DROP (as m166), SAL (salience at arrival), UW_one/sal/top/shuf/cell; WDEV = largest
|mean weight - 1| over visual rows (check)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r172'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m100lib, m90lib, memc3
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL}); SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
NL = len(FULL); FBASE = list(m100lib.FACL); WCAP = 5.0; TOPF = 0.25; NAMES = ['one', 'sal', 'top', 'shuf', 'cell']

def queries_sel(H, li, pos_ids, n=128):
    """memc3.queries verbatim (same random draw), also returning the sampled rows of the chunk."""
    attn = lm.layers[li].self_attn; h = H[li]; L = h.shape[0]; sel = torch.randperm(L, device=DEV)[:n]
    q, _ = torch.chunk(attn.q_proj(h[sel]).view(len(sel), -1, attn.head_dim * 2), 2, dim=-1)
    q = attn.q_norm(q).transpose(0, 1)[None]
    cos, sin = lm.rotary_emb(h[None, sel], pos_ids[:, :, sel]); q, _ = memc3._rope(q, q, cos, sin)
    return q, sel

@torch.no_grad()
def stream172(S, seed, VCc, nsched, nsec, facl):
    """m166 stream166 (= m164 stream150, ret='score') with the T017 logging. Returns cache, lay, st, log."""
    FACL_ = facl; nstore = sum(1 for f in FACL_ if f > 0); torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; cache = fwd(S, 0, P, None); NKV = cache.layers[FULL[0]].keys.shape[1]; NKVH['n'] = NKV
    otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    st = dict(over_base_max=-10 ** 9, n_evict=0); vc = {f: 0 for f in set(FACL_) if f > 0}
    NT = S['spans'][-1][1]
    # ---- logging state (never read by the stream)
    SJ = [j for j in range(NL) if FACL_[j] > 0]
    cell = torch.full((NT,), -1, dtype=torch.long, device=DEV); arr = torch.full((NT,), -1, dtype=torch.long, device=DEV); ext = torch.full((NT,), -1, dtype=torch.long, device=DEV)
    for k_, (a_s, b_s) in enumerate(S['spans']):
        m_ = S['ids'][a_s:b_s] == VTOK; c_ = torch.cumsum(m_.long(), 0) - 1; cell[a_s:b_s] = torch.where(m_, c_, torch.full_like(c_, -1)); arr[a_s:b_s] = k_
    NCELL = int(cell.max()) + 1; nan = float('nan'); GEN = torch.Generator(device='cpu')
    LG = {j: dict(U=torch.full((NKV, NT), nan, device=DEV), DROP=torch.full((NKV, NT), -1, dtype=torch.int32, device=DEV),
                  SAL=torch.full((NKV, NT), nan, device=DEV), **{f'UW_{n_}': torch.zeros(NKV, NT, device=DEV) for n_ in NAMES},
                  CS=torch.zeros(NKV, NCELL, device=DEV), CN=torch.zeros(NCELL, device=DEV)) for j in SJ}
    WDEV = [0.0]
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
            qv, sel = queries_sel(H, li, S['pos'][:, :, a:b], n=128)
            a_ = att_(qv, cache.layers[li].keys)
            g = LG[j]; Nk = a_.shape[-1]; G = a_.shape[0] // NKV; nq = a_.shape[1]
            o = P + otok[j].shape[1]
            # -- logging: in-chunk salience (columns of chunk k are the last L of the cache)
            assert o + nprev + L == Nk, ('layout', k, o, nprev, L, Nk)
            R = a_[:, :, o + nprev:].clone(); R[:, torch.arange(nq, device=DEV), sel] = 0      # (Hq, nq, L), own row excluded
            salK = R.sum(1).view(NKV, G, L).sum(1); del R                                        # (NKV, L), by token of chunk k
            g['SAL'][:, a:b] = salK
            vrow = cell[a + sel] >= 0; nv = int(vrow.sum()); s = salK[:, sel]                   # per sampled row
            W = {n_: torch.ones(NKV, nq, device=DEV) for n_ in NAMES}
            if nv:
                sv = s[:, vrow]; ws = (sv / sv.mean(1, keepdim=True).clamp_min(1e-30)).clamp(max=WCAP); ws = ws / ws.mean(1, keepdim=True)
                W['sal'][:, vrow] = ws
                ntop = max(1, int(round(TOPF * nv))); wt = torch.zeros_like(sv); wt.scatter_(1, sv.topk(ntop, dim=1).indices, nv / ntop); W['top'][:, vrow] = wt
                perm = torch.stack([torch.randperm(nv, generator=GEN.manual_seed(172 * 100003 + k * 7 + h_)) for h_ in range(NKV)]).to(DEV)
                W['shuf'][:, vrow] = ws.gather(1, perm)
                rc = cell[a + sel][vrow]; has = g['CN'][rc] > 0
                if bool(has.any()):
                    cm = torch.where(has[None], g['CS'][:, rc] / g['CN'][rc].clamp_min(1)[None], torch.full_like(sv, nan))
                    fill = torch.nanmean(cm, 1, keepdim=True); cm = torch.where(has[None], cm, fill); W['cell'][:, vrow] = cm / cm.mean(1, keepdim=True).clamp_min(1e-30)
                for n_ in ('sal', 'top', 'shuf', 'cell'): WDEV[0] = max(WDEV[0], float((W[n_][:, vrow].mean(1) - 1).abs().max()))
                vt = cell[a:b] >= 0; ct = cell[a:b][vt]                                          # update the per-cell history after use (causal)
                g['CS'].index_add_(1, ct, salK[:, vt]); g['CN'].index_add_(0, ct, torch.ones(len(ct), device=DEV))
            if nprev:
                ix = o + mrec.nonzero().squeeze(1)
                got = a_[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1)
                ruse[j][:, mrec] += got
                # -- logging: weighted votes
                tk = rtok[:nprev]; Ai = a_[:, :, ix].view(NKV, G, nq, nprev)
                for n_ in NAMES: g[f'UW_{n_}'][:, tk] += torch.einsum('kgqn,kq->kn', Ai, W[n_])
                del Ai
            del a_
        nf = 0
        while True:
            rc = rchk[nf:]; rchunks = torch.unique(rc)
            if len(rc) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); nf += int((rc == kk).sum())
        lv = rtok[:nf]; nrec = len(rtok) - nf; base = max(0, nsched[k] - P - nrec)
        for f in vc: vc[f] = min(f * base, vc[f] + nf)
        ns = int(nsec[k]); carve = (NL * ns + nstore - 1) // nstore; tot = 0
        newsc = [ruse[j][:, :nf] for j in range(NL)]
        ext[lv] = k
        for j in SJ:
            LG[j]['U'][:, lv] = newsc[j]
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
            if f > 0 and nc_:   # -- logging: removed now = candidates not kept
                D_ = LG[j]['DROP']; D_.scatter_(1, ctok, k); D_.scatter_(1, ctok.gather(1, ki), -1)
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
    for j in SJ: del LG[j]['CS'], LG[j]['CN']
    log = dict(cell=cell, arr=arr, ext=ext, LG=LG, SJ=SJ, WDEV=WDEV[0], NCELL=NCELL)
    return cache, lay, st, log

def save(v, log, meta):
    out = dict(cell=log['cell'].cpu().numpy().astype(np.int16), arr=log['arr'].cpu().numpy().astype(np.int32), ext=log['ext'].cpu().numpy().astype(np.int32))
    for j in log['SJ']:
        for key, t in log['LG'][j].items():
            out[f'L{FULL[j]}_{key}'] = t.cpu().numpy()
    np.savez_compressed(f'{OD}/{v}.tmp.npz', **out); os.replace(f'{OD}/{v}.tmp.npz', f'{OD}/{v}.npz')
    json.dump(meta, open(f'{OD}/{v}.json.tmp', 'w')); os.replace(f'{OD}/{v}.json.tmp', f'{OD}/{v}.json')

srt = sorted(VALL, key=lambda v: need[v]); PICK = [srt[int(round(q * (len(srt) - 1)))] for q in np.linspace(0, 1, 20)]   # = m166.py
if args.smoke: PICK = PICK[:1]
PICK = PICK[args.part::args.nparts]
print('videos', PICK, 'gpu', GPU, flush=True)
FIRST = [bool(args.smoke) or args.part == 0]; FAIL = [False]
for v in PICK:
    if os.path.exists(f'{OD}/{v}.npz') and os.path.exists(f'{OD}/{v}.json'):   # resumed: a saved failed check still fails the job (review 172 #1)
        if not json.load(open(f'{OD}/{v}.json'))['smoke'].get('pass', False): FAIL[0] = True; print('CHECK', v, 'saved earlier with a failed check', flush=True)
        continue
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); VCc = vision_all(S)
    nsched = [min(MBUD, S['spans'][k_][1]) for k_ in range(nC)]; nsec = [0] * nC; SM = {}
    t1 = time.time(); cache, lay, st, log = stream172(S, int(SIDX[v]), VCc, nsched, nsec, FBASE); ts = round(time.time() - t1, 1)
    SM['weight_mean_dev'] = log['WDEV']
    done = log['ext'] >= 0; rel = 0.0
    for j_ in log['SJ']:
        g = log['LG'][j_]; u = g['U'][:, done]; rel = max(rel, float(((g['UW_one'][:, done] - u).abs() / u.abs().clamp_min(1e-6)).max()))
    SM['UW_one_eq_U_maxrel'] = rel
    if FIRST[0]:
        ref, _, _ = stream100(S, int(SIDX[v]), VCc, nsched, nsec)
        SM['stream172_eq_stream100'] = bool(all(torch.equal(cache.layers[li].keys, ref.layers[li].keys) and torch.equal(cache.layers[li].values, ref.layers[li].values) for li in FULL)); del ref
        FIRST[0] = False
    SM['pass'] = bool(SM.get('stream172_eq_stream100', True) and rel < 1e-4 and SM['weight_mean_dev'] < 1e-4)
    print('CHECK', v, json.dumps(SM), flush=True)
    if not SM['pass']: FAIL[0] = True
    meta = dict(video=v, nC=nC, P=S['P'], NT=S['spans'][-1][1], store_layers=[FULL[j] for j in log['SJ']], old_per_layer=[d['old'] for d in lay], smoke=SM,
                NCELL=log['NCELL'], sec_stream=ts, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE,
                model=os.environ.get('MEMC_MODEL', ''), WCAP=WCAP, TOPF=TOPF)
    save(v, log, meta)
    print(v, 'chunks', nC, 'stream_sec', ts, 'total', round(time.time() - t0, 1), flush=True)
    del S, VCc, cache, log; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    if FAIL[0] and args.smoke: break
print('ALL_DONE172' if not FAIL[0] else 'CHECK_FAILED172', flush=True); sys.stdout.flush(); os._exit(3 if FAIL[0] else 0)
