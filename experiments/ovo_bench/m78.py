"""ovo-78 phase 1 (segment-premise diagnostic, no training). One job step per video:
  main stream = ovo-75 H8192 (per-(layer, KV head) retention, M 8192, recent 1024; same operations and seed) plus (i) a CPU snapshot of
  the DeltaNet state at the start of every tracked segment and (ii) a CPU stash of K/V and retention scores of tracked-segment tokens
  at the moment they leave the recent window (tokens still recent at the end are stashed with their current usage).
  Segments per question: own = evidence chunks [floor(ev_a), ceil(ev_b)) widened about the centre to >= segmin s, centre-cropped to
  <= segmax s; ctrl = same length in the same video, >= gap s away from the evidence (fallback: from the crop).
  Side pass per segment: prefix KV + main-stream DeltaNet state at segment start, then every 1-s chunk of the segment chunk by chunk
  (2 fps, main resolution); then (a) fixed prompt + KMAX placeholder tokens -> their K/V (8 full layers) and block outputs at HL;
  (b) from the same post-segment state, user turn closed with a describe prompt, KMAX greedy tokens (special tokens masked) -> K/V.
  Fine same-byte tokens per (layer, KV head): top-KMAX retention-score tokens of the segment ('fine'); 'fx' = top-KMAX among those not
  in that head's final store. Reads: B = H8192 answer; full-segment ceiling (prefix + all segment KV, prefix DeltaNet state);
  step 4 = H8192 store + KMAX extra entries (own / ctrl x ph / cap / fx); chk = prefix + own ph32 (compared in phase 2)."""
import os, sys, json, time, math, argparse, copy
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--videos', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--M', type=int, default=8192); ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--nq', type=int, default=128); ap.add_argument('--seed_index', default='r47_seed_index.json')
ap.add_argument('--basis', default='results/r78/keybasis.pt'); ap.add_argument('--fcheck', default='auto'); ap.add_argument('--rr', type=int, default=8); ap.add_argument('--nextra', type=int, default=5)
ap.add_argument('--segmin', type=int, default=16); ap.add_argument('--segmax', type=int, default=60); ap.add_argument('--gap', type=int, default=30)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m78lib import *
import torch, numpy as np
OD = os.path.abspath(args.outdir); os.makedirs(f'{OD}/p1', exist_ok=True)
SEL = json.load(open(args.qsel)); VALL = SEL['videos']; SIDX = json.load(open(args.seed_index))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
if args.videos: vids = args.videos.split(',')
elif args.smoke: vids = [sorted(VALL, key=lambda v: need[v])[0]]
else: vids = assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
SMOKEV = sorted(VALL, key=lambda v: need[v])[0]
_byl = [v for v in sorted(VALL, key=lambda v: (need[v], v)) if v != SMOKEV]
FCHECK = set([_byl[i] for i in (3, 8, 13, 17)] if args.fcheck == 'auto' else [u for u in args.fcheck.split(',') if u])
print('formula-check videos', sorted(FCHECK), flush=True)
def att_(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
PH_PROMPT = '\nSummary of this part of the video:'
PH_ID = None
for cand in [' .', '.', ' _', '_']:
    t_ = proc.tokenizer.encode(cand, add_special_tokens=False)
    if len(t_) == 1: PH_ID, PH_STR = t_[0], cand; break
assert PH_ID is not None
DESC = '\nDescribe what happens in this part of the video in detail, including people, objects, on-screen text and actions.'
PH_IDS = torch.tensor(proc.tokenizer.encode(PH_PROMPT, add_special_tokens=False) + [PH_ID] * KMAX, device=DEV)
DESC_IDS = torch.tensor(proc.tokenizer.encode(DESC + post_q, add_special_tokens=False), device=DEV)
NV = model.lm_head.out_features; SPECM = torch.zeros(NV, dtype=torch.bool, device=DEV)
SPECM[[i for i in set(proc.tokenizer.all_special_ids) | {int(k) for k in proc.tokenizer.added_tokens_decoder.keys()} if i < NV]] = True
SPECM[len(proc.tokenizer):] = True
print('placeholder', repr(PH_STR), PH_ID, 'PH_IDS', len(PH_IDS), 'DESC_IDS', len(DESC_IDS), 'masked ids', int(SPECM.sum()), flush=True)
def seg_own(x, nC):
    a, b = float(x['ev_a']), float(x['ev_b']); lo, hi = min(a, b), max(a, b)
    s0 = max(0, min(nC - 1, int(math.floor(lo)))); s1 = max(s0 + 1, min(nC, int(math.ceil(hi))))
    L = s1 - s0
    if L < args.segmin and nC >= args.segmin:
        c = (s0 + s1) / 2.0; s0 = max(0, min(nC - args.segmin, int(round(c - args.segmin / 2.0)))); s1 = s0 + args.segmin
    elif L > args.segmax:
        c = (s0 + s1) // 2; s0 = c - args.segmax // 2; s1 = s0 + args.segmax
    return s0, s1
def seg_ctrl(s0, s1, x, nC):
    L = s1 - s0; ea = int(math.floor(min(x['ev_a'], x['ev_b']))); eb = int(math.ceil(max(x['ev_a'], x['ev_b'])))
    for lo, hi in ((ea - args.gap, eb + args.gap), (s0 - args.gap, s1 + args.gap)):
        for j in range(400):
            t = (s0 + nC // 2 + j * 97) % (nC - L + 1)
            if t + L <= lo or t >= hi: return (t, t + L), int(lo == ea - args.gap)
    return ((0, L) if s0 >= L else (nC - L, nC)), -1
NKV = None
@torch.no_grad()
def stream78(S, seed, VCc, nsched, WN, starts, track):
    """ovo-75 stream75 mode 'H' (identical operations) + DeltaNet snapshots at `starts` and K/V/score stash for `track` chunks."""
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; C = len(FULL) * NKV
    cache = fwd(S, 0, P, None)
    tok = torch.arange(P, device=DEV)[None].repeat(C, 1); use = torch.zeros(C, P, device=DEV); scr = torch.zeros(C, P, device=DEV)
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV); nold = 0; nev = 0; deficit = 0
    SNAP, STASH = {}, {}
    def stash(kk, m, sc_):
        STASH[kk] = dict(K={li: cache.layers[li].keys[:, :, m].cpu() for li in FULL}, V={li: cache.layers[li].values[:, :, m].cpu() for li in FULL},
                         sc=sc_[:, m].cpu(), tp=tok[0, m].cpu())
    for k in range(nC):
        if k in starts: SNAP[k] = {i: (r.cpu(), cv.cpu()) for i, (r, cv) in lin_states(cache).items()}
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        tok = torch.cat([tok, torch.arange(a, b, device=DEV)[None].expand(C, -1)], 1)
        use = torch.cat([use, torch.zeros(C, L, device=DEV)], 1); scr = torch.cat([scr, torch.zeros(C, L, device=DEV)], 1)
        kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        H = CAP['H']; mrec = (kind == 2) & (chk != k); nm_ = int(mrec.sum())
        for j, li in enumerate(FULL):
            a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys)
            if nm_: use[j * NKV:(j + 1) * NKV, mrec] += a_[:, :, mrec].sum(1).view(NKV, -1, nm_).sum(1)
            del a_
        while True:
            rec = kind == 2; rchunks = torch.unique(chk[rec])
            if int(rec.sum()) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); m = rec & (chk == kk); kind[m] = 1; nf = int(m.sum())
            scr[:, m] = use[:, m]
            if kk in track: stash(kk, m, scr)
            nold += nf
        nrec = int((kind == 2).sum()); assert bool((kind[P:P + nold] == 1).all()) and bool((kind[P + nold:] == 2).all())
        cap_old = max(0, nsched[k] - P - nrec)
        if nold > cap_old:
            N = kind.shape[0]; sc = scr[:, P:P + nold]
            ki = sc.topk(cap_old, dim=1).indices.sort(1).values
            full = torch.cat([torch.arange(P, device=DEV)[None].expand(C, -1), ki + P, torch.arange(P + nold, N, device=DEV)[None].expand(C, -1)], 1)
            for j, li in enumerate(FULL):
                Lr = cache.layers[li]; ix = full[j * NKV:(j + 1) * NKV][None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
            tok = tok.gather(1, full); use = use.gather(1, full); scr = scr.gather(1, full)
            kind = torch.cat([kind[:P], torch.ones(cap_old, dtype=torch.int8, device=DEV), kind[P + nold:]]); chk = torch.cat([chk[:P], torch.full((cap_old,), -2, dtype=torch.long, device=DEV), chk[P + nold:]])
            nold = cap_old; nev += 1
        deficit += max(0, nsched[k] - kind.shape[0])
        assert cache.layers[FULL[0]].keys.shape[2] == kind.shape[0] == tok.shape[1]
    nlate = 0
    for kk in sorted(track):
        if kk not in STASH:
            m = (kind == 2) & (chk == kk); assert bool(m.any()), kk; stash(kk, m, use); nlate += 1
    rs = int(tok[0, P + nold]); assert bool((tok[0, P + nold:] == torch.arange(rs, S['spans'][-1][1], device=DEV)).all())
    return cache, tok, rs, dict(nold=nold, deficit=deficit, n_evict_steps=nev, n_entries_end=int(tok.shape[1]), stash_recent_end=nlate), SNAP, STASH
@torch.no_grad()
def side(S, c0, snap, s0, s1, VCc):
    sc = copy.deepcopy(c0); set_lin(sc, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in snap.items()})
    for k in range(s0, s1):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); sc = fwd(S, a, b, sc, [k]); S['VC'].pop(k, None)
    ep = maxpos(S, s1 - 1); n0 = sc.layers[FULL[0]].keys.shape[2]; lin0 = lin_states(sc); kv0 = kv_of(sc)
    hs, Cc = run_ids(sc, PH_IDS, ep, cap=True)
    o = dict(s0=s0, s1=s1, ep=ep, nseg_tok=n0 - S['P'],
             phK={li: sc.layers[li].keys[:, :, -KMAX:].cpu() for li in FULL}, phV={li: sc.layers[li].values[:, :, -KMAX:].cpu() for li in FULL},
             phH=torch.stack([Cc[('block', l)][-KMAX:].float() for l in HL]).half().cpu(), php0=ep + 1 + len(PH_IDS) - KMAX)
    del Cc; set_kv(sc, kv0); set_lin(sc, lin0)
    hs, _ = run_ids(sc, DESC_IDS, ep); hn = hs[-1]; pos = ep + len(DESC_IDS); gen = []
    for t in range(KMAX):
        g = model.lm_head(hn).float(); g[SPECM] = float('-inf'); nt = int(g.argmax()); gen.append(nt)
        hs, _ = run_ids(sc, torch.tensor([nt], device=DEV), pos); hn = hs[-1]; pos += 1
    o.update(capK={li: sc.layers[li].keys[:, :, -KMAX:].cpu() for li in FULL}, capV={li: sc.layers[li].values[:, :, -KMAX:].cpu() for li in FULL},
             capp0=ep + len(DESC_IDS) + 1, gen=gen, captext=proc.tokenizer.decode(gen))
    assert sc.layers[FULL[0]].keys.shape[2] == n0 + len(DESC_IDS) + KMAX
    set_kv(sc, kv0); set_lin(sc, lin0)
    return sc, o
def fine_sel(STASH, s0, s1, tokf):
    ks = list(range(s0, s1))
    K = {li: torch.cat([STASH[c]['K'][li] for c in ks], 2) for li in FULL}; V = {li: torch.cat([STASH[c]['V'][li] for c in ks], 2) for li in FULL}
    sc = torch.cat([STASH[c]['sc'] for c in ks], 1).float(); tp = torch.cat([STASH[c]['tp'] for c in ks]); n = len(tp); C = sc.shape[0]
    inst = torch.stack([torch.isin(tp, tokf[r]) for r in range(C)])
    top = sc.topk(min(KMAX, n), dim=1).indices; nfree = (~inst).sum(1)
    if int(nfree.min()) < KMAX: print('  WARNING fewer than KMAX not-kept tokens', s0, s1, int(nfree.min()), flush=True)
    topx = sc.masked_fill(inst, float('-inf')).topk(min(KMAX, n), dim=1).indices
    o = dict(fineK={}, fineV={}, fxK={}, fxV={}, n_tok=n, in_store_mean=float(inst.float().sum(1).mean()), fine_in_store=float(torch.gather(inst, 1, top).float().mean()))
    for j, li in enumerate(FULL):
        for nm, ix in (('fine', top), ('fx', topx)):
            I = ix[j * NKV:(j + 1) * NKV]
            o[nm + 'K'][li] = torch.stack([K[li][0, h, I[h]] for h in range(NKV)])[None].contiguous()
            o[nm + 'V'][li] = torch.stack([V[li][0, h, I[h]] for h in range(NKV)])[None].contiguous()
    return o
def ENT(s, typ, k=KMAX): return {li: (s[typ + 'K'][li][:, :, :k], s[typ + 'V'][li][:, :, :k]) for li in FULL}
FL = FULL[:4]
@torch.no_grad()
def qcap(cache, mp, sid):
    """real question queries (post q_norm + RoPE) of every suffix token at layers FL, read on the H8192 store; cache restored."""
    st = lin_states(cache); orig = kv_of(cache); CAP['on'] = True; CAP['H'] = {}
    try:
        L = len(sid); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1); run_ids(cache, sid, mp); H = CAP['H']; Q = {}
        for li in FL:
            A = lm.layers[li].self_attn; h = H[li]; q, _ = torch.chunk(A.q_proj(h).view(L, -1, A.head_dim * 2), 2, dim=-1)
            q = A.q_norm(q).transpose(0, 1)[None]; cos, sin = lm.rotary_emb(h[None], p); q, _ = apply_rotary_pos_emb(q, q, cos, sin); Q[li] = q[0].float()
    finally:
        CAP['on'] = False; set_kv(cache, orig); set_lin(cache, st)
    return Q
def key_basis(STASH):
    """per (layer in FL, KV head): top-rr principal directions of the stashed (post-RoPE) keys."""
    B = {}
    for li in FL:
        K = torch.cat([STASH[c]['K'][li] for c in sorted(STASH)], 2)[0].to(DEV).float(); Bh = []
        for h in range(K.shape[0]):
            X = K[h] - K[h].mean(0); ev, evec = torch.linalg.eigh(X.T @ X / len(X)); Bh.append(evec[:, -args.rr:].flip(1).cpu())
        B[li] = torch.stack(Bh)
    return B
FM = ['lz_true', 'err_lz_gauss', 'err_lz_kept', 'err_lz_keptw', 'err_lz_more', 'err_ro_gauss', 'err_ro_mean', 'err_ro_kept', 'err_ro_more']
@torch.no_grad()
def formula(STASH, s0, s1, tokf, Q, basis):
    """one segment, one question: per layer FL, per query head, at the last suffix token and averaged over suffix tokens.
    true = exact log Z and read-out (softmax-weighted V) over ALL tokens of the segment as encoded in this stream;
    gauss = log n + s q.mu + min(s^2/2 (P'q)' S (P'q), s |P'q| R), read-out vbar + s C P'q (P = offline key basis, r dims, S = projected
    key covariance, C = value-key covariance, R = max |P'(k - mu)|); kept = only the segment tokens in that head's final store
    (keptw: log Z + log(n / n_kept)); more = kept + the next `nextra` fine-path tokens (byte match to the statistics)."""
    ks = list(range(s0, s1)); tp = torch.cat([STASH[c]['tp'] for c in ks]); out = np.full((len(FL), 16, 2, len(FM)), np.nan, np.float32); nk = np.zeros((len(FL), NKV), np.int32)
    for a_, li in enumerate(FL):
        j = FULL.index(li); K = torch.cat([STASH[c]['K'][li] for c in ks], 2)[0].to(DEV).float(); V = torch.cat([STASH[c]['V'][li] for c in ks], 2)[0].to(DEV).float()
        sc = torch.cat([STASH[c]['sc'] for c in ks], 1)[j * NKV:(j + 1) * NKV].to(DEV).float(); q = Q[li]; rep = q.shape[0] // NKV; scal = float(lm.layers[li].self_attn.scaling)
        for h in range(NKV):
            Kh, Vh, qh = K[h], V[h], q[h * rep:(h + 1) * rep]; n = Kh.shape[0]
            A = scal * qh @ Kh.T; lzt = torch.logsumexp(A, -1); ot = torch.softmax(A, -1) @ Vh
            mu = Kh.mean(0); P = basis[li][h].to(DEV).float(); Zc = (Kh - mu) @ P; S_ = Zc.T @ Zc / n; Rr = Zc.norm(dim=1).max()
            vb = Vh.mean(0); Cv = (Vh - vb).T @ Zc / n; pq = qh @ P
            quad = 0.5 * scal ** 2 * torch.einsum('abi,ij,abj->ab', pq, S_, pq); lzg = math.log(n) + scal * qh @ mu + torch.minimum(quad, scal * pq.norm(dim=-1) * Rr)
            og = vb + scal * pq @ Cv.T
            inst = torch.isin(tp, tokf[j * NKV + h]).to(DEV); nkh = int(inst.sum()); nk[a_, h] = nkh
            more = inst.clone(); free = (~inst).nonzero().squeeze(1)
            if len(free): more[free[sc[h][free].topk(min(args.nextra, len(free))).indices]] = True
            rel = lambda o: (o - ot).norm(dim=-1) / ot.norm(dim=-1).clamp_min(1e-6)
            Am = A[..., more]; lzm = torch.logsumexp(Am, -1); om = torch.softmax(Am, -1) @ Vh[more]
            cols = {'lz_true': lzt, 'err_lz_gauss': (lzg - lzt).abs(), 'err_lz_more': (lzm - lzt).abs(), 'err_ro_gauss': rel(og),
                    'err_ro_mean': rel(vb.expand_as(ot)), 'err_ro_more': rel(om)}
            if nkh:
                Ak = A[..., inst]; lzk = torch.logsumexp(Ak, -1); ok_ = torch.softmax(Ak, -1) @ Vh[inst]
                cols.update(err_lz_kept=(lzk - lzt).abs(), err_lz_keptw=(lzk + math.log(n / nkh) - lzt).abs(), err_ro_kept=rel(ok_))
            for m, t in cols.items():
                out[a_, h * rep:(h + 1) * rep, 0, FM.index(m)] = t[:, -1].cpu().numpy(); out[a_, h * rep:(h + 1) * rep, 1, FM.index(m)] = t.mean(1).cpu().numpy()
    return out, nk
def cpu_full(v):
    V = Vid(v, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return Bc
def one_video(v, Bc):
    global NKV
    t0 = time.time(); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); mp = maxpos(S, nC - 1); P = S['P']; tim = {}
    seed = 0 * 100003 + int(SIDX[v]); qs = qof(v)
    if args.smoke: qs = qs[:args.smoke]
    c0 = fwd(S, 0, P, None); NKV = c0.layers[FULL[0]].keys.shape[1]; c0lin = lin_states(c0); c0r = copy.deepcopy(c0)
    SEG, sidx, QI = [], {}, {}
    def addseg(s0, s1):
        if (s0, s1) not in sidx: sidx[(s0, s1)] = len(SEG); SEG.append(dict(s0=s0, s1=s1))
        return sidx[(s0, s1)]
    for i in qs:
        x = QALL[i]; o_ = seg_own(x, nC); c_, cfl = seg_ctrl(*o_, x, nC); sid = suffix(x, post_q)
        QI[i] = dict(own=addseg(*o_), ctrl=addseg(*c_), ctrl_clear_of_evidence=cfl, sid=sid, tsp=opt_spans(x, sid), gt=x['gt'],
                     ev=(float(x['ev_a']), float(x['ev_b'])), s4={})
    starts = {s['s0'] for s in SEG}; track = {k for s in SEG for k in range(s['s0'], s['s1'])}
    t1 = time.time(); VCc = {}
    for i0 in range(0, nC, args.block):
        ks = list(range(i0, min(i0 + args.block, nC))); visb(S, ks)
        for k in ks: VCc[k] = S['VC'].pop(k).cpu()
    tim['vision'] = round(time.time() - t1, 1)
    ends = [S['spans'][k][1] for k in range(nC)]
    t1 = time.time(); cache, tokf, rs, stinfo, SNAP, STASH = stream78(S, seed, VCc, [min(args.M, e) for e in ends], args.recent, starts, track)
    tim['stream'] = round(time.time() - t1, 1); tokc = tokf.cpu()
    t1 = time.time()
    for i in qs: QI[i]['B_lg'], QI[i]['B_opt'] = read78(cache, mp, QI[i]['sid'], QI[i]['tsp'])
    tim['B_reads'] = round(time.time() - t1, 1)
    t1 = time.time(); chk3 = None
    for j, s in enumerate(SEG):
        sc, o_ = side(S, c0, SNAP[s['s0']], s['s0'], s['s1'], VCc); s.update(o_)
        if s['s0'] > 0:   # layer-3 keys of the whole segment depend only on DeltaNet layers 0-2: side pass must reproduce the main stream bit for bit
            K3 = torch.cat([STASH[c]['K'][FULL[0]] for c in range(s['s0'], s['s1'])], 2); d3 = float((sc.layers[FULL[0]].keys[:, :, P:].cpu().float() - K3.float()).abs().max())
            if chk3 is None:
                n_ = STASH[s['s0']]['K'][FULL[1]].shape[2]; d7 = float((sc.layers[FULL[1]].keys[:, :, P:P + n_].cpu().float() - STASH[s['s0']]['K'][FULL[1]].float()).abs().max())
                chk3 = dict(first_seg=(s['s0'], s['s1']), layer7_maxabs_first_chunk=d7, layer3_maxabs_all=0.0, nseg=0)
            chk3['layer3_maxabs_all'] = max(chk3['layer3_maxabs_all'], d3); chk3['nseg'] += 1
        for i in qs:
            for role in ('own', 'ctrl'):
                if QI[i][role] == j: QI[i]['full_' + role] = read78(sc, mp, QI[i]['sid'], QI[i]['tsp'], state=c0lin)
        del sc; torch.cuda.empty_cache()
        s.update(fine_sel(STASH, s['s0'], s['s1'], tokc))
    tim['side'] = round(time.time() - t1, 1); print('  CHECK side vs main keys', chk3, flush=True)
    if args.smoke and not os.path.exists(args.basis):
        BAS = key_basis(STASH); torch.save(BAS, args.basis); print('  basis saved from', v, args.basis, flush=True)
    if v in FCHECK or args.smoke:
        t1 = time.time(); BAS = torch.load(args.basis); FO, NK = [], []
        for i in qs:
            s_ = SEG[QI[i]['own']]; Qq = qcap(cache, mp, QI[i]['sid']); o_, nk_ = formula(STASH, s_['s0'], s_['s1'], tokc, Qq, BAS); FO.append(o_); NK.append(nk_)
        os.makedirs(f'{OD}/fchk', exist_ok=True)
        np.savez(f'{OD}/fchk/{v}.npz', ids=np.array(qs), video=np.array([v] * len(qs)), out=np.stack(FO), nkept=np.stack(NK), metrics=np.array(FM), layers=np.array(FL),
                 seg=np.array([[SEG[QI[i]['own']]['s0'], SEG[QI[i]['own']]['s1']] for i in qs]), basis_from_same_video=int(args.smoke == 1 or v == SMOKEV), rr=args.rr, nextra=args.nextra)
        tim['formula'] = round(time.time() - t1, 1); print('  formula check', v, 'median err logZ gauss/kept/more (last token)', [round(float(np.nanmedian(np.stack(FO)[..., 0, FM.index(m)])), 3) for m in ('err_lz_gauss', 'err_lz_kept', 'err_lz_more')], flush=True)
    del STASH, SNAP
    t1 = time.time()
    for i in qs:
        for role in ('own', 'ctrl'):
            s = SEG[QI[i][role]]
            for typ in ('ph', 'cap', 'fx'):
                orig = with_entries(cache, ENT(s, typ))
                try: QI[i]['s4'][f'{typ}32_{role}'] = read78(cache, mp, QI[i]['sid'], QI[i]['tsp'])[0]
                finally: set_kv(cache, orig)
    i0 = qs[0]; QI[i0]['chk_ph32_own'] = prefix_read(c0r, ENT(SEG[QI[i0]['own']], 'ph'), mp, QI[i0]['sid'], QI[i0]['tsp'])[0]
    tim['s4_reads'] = round(time.time() - t1, 1)
    bit = None
    if args.smoke:
        Bpost = [read78(cache, mp, QI[i]['sid'], QI[i]['tsp'])[0] for i in qs]
        same_after = all(torch.equal(a, QI[i]['B_lg']) for a, i in zip(Bpost, qs))
        c2, tk2, _, _, _, _ = stream78(S, seed, VCc, [min(args.M, e) for e in ends], args.recent, set(), set())
        B2 = [read78(c2, mp, QI[i]['sid'], QI[i]['tsp'])[0] for i in qs]; same_nohook = all(torch.equal(a, QI[i]['B_lg']) for a, i in zip(B2, qs))
        same_store = bool(torch.equal(tk2, tokf)) and all(torch.equal(c2.layers[li].keys, cache.layers[li].keys) for li in FULL)
        bit = dict(B_identical_after_side_passes_and_inserts=same_after, B_identical_to_stream_without_snapshots=same_nohook, store_identical=same_store)
        print('  BITWISE main stream unaffected:', bit, flush=True); del c2, tk2; torch.cuda.empty_cache()
    r75 = f'results/r75/v/{v}.jsonl'; cmp75 = None
    if os.path.exists(r75):
        R75 = {r['id']: r['R']['H8192']['lg'] for r in map(json.loads, open(r75)) if r['kind'] == 'q'}
        dd = [float((QI[i]['B_lg'] - torch.tensor(R75[i])).abs().max()) for i in qs if i in R75]
        ag = [int(QI[i]['B_lg'].argmax()) == int(np.argmax(R75[i])) for i in qs if i in R75]
        cmp75 = dict(n=len(dd), max_abs=max(dd), argmax_agree=sum(ag))
    for i in qs: QI[i]['sid'] = QI[i]['sid'].tolist()
    out = dict(v=v, nC=nC, P=P, mp=mp, pre_ids=S['ids'][:P].cpu(), pre_pos=S['pos'][:, :, :P].cpu(),
               c0K={li: c0.layers[li].keys.cpu() for li in FULL}, c0V={li: c0.layers[li].values.cpu() for li in FULL},
               c0lin={i: (r.cpu(), cv.cpu()) for i, (r, cv) in c0lin.items()}, segs=SEG, q=QI, stream=stinfo, sec=tim, chk_side=chk3, cmp_r75=cmp75, bitwise=bit,
               ph=dict(prompt=PH_PROMPT, tok=PH_STR, desc=DESC, kmax=KMAX, HL=HL), smoke=args.smoke)
    f = f'{OD}/p1/{v}.pt'; torch.save(out, f + '.tmp'); os.replace(f + '.tmp', f)
    nB = sum(int(QI[i]['B_lg'].argmax()) == QI[i]['gt'] for i in qs); nF = sum(int(QI[i]['full_own'][0].argmax()) == QI[i]['gt'] for i in qs)
    print(v, 'chunks', nC, 'q', len(qs), 'segs', len(SEG), 'seg_len_mean', round(float(np.mean([s['s1'] - s['s0'] for s in SEG])), 1), 'times', tim,
          'total', round(time.time() - t0, 1), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), 'B_right', nB, 'fullseg_right', nF, 'cmp_r75', cmp75, stinfo, flush=True)
    if args.smoke:
        for s in SEG[:4]: print('  CAPTION', s['s0'], s['s1'], repr(s['captext']), 'fine_in_store', round(s['fine_in_store'], 3), 'n_tok', s['n_tok'], flush=True)
        x = QALL[qs[0]]; print('  OPT SPANS', [proc.tokenizer.decode([QI[qs[0]]['sid'][t] for t in tt]) for tt in QI[qs[0]]['tsp']], x['options'], flush=True)
    del S, VCc, cache; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
from concurrent.futures import ThreadPoolExecutor
todo = [v for v in vids if not os.path.exists(f'{OD}/p1/{v}.pt')]
EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(cpu_full, todo[0])} if todo else {}
for j, v in enumerate(todo):
    Bc = fut.pop(v).result()
    if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(cpu_full, todo[j + 1])
    one_video(v, Bc); del Bc
print('ALL_DONE', flush=True)
