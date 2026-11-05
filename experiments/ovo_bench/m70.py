"""ovo-70 (2026-11-05): m69.py on all of LVBench (103 videos / 1,549 q), modes B0,B1,B2 (no B3); otherwise identical to m69.py.
ovo-69 (2026-11-04): reallocating per-(layer, KV head) retention between early and late full-attention layers, true streaming.
ovo-65's 20 videos / 314 q. Per video in one job: S1 store A as is (gives the per-chunk entry counts n1[k]), then four per-cell streams
(ovo-65 S3 rule: each (layer, KV head) keeps its own old tokens by its own later-use; prefix + recent window kept everywhere). Per layer the old
capacity after chunk k = factor x (n1[k] - P - n_recent):
  B0 all layers 1 (= ovo-65 S3); B1 layers 3/7/11/15 factor 2, layers 19/23/27/31 factor 0 (only prefix + recent window, also while video
  tokens are encoded) -> same total entries as B0; B2 early 1, late 0; B3 all 2 (about 2x bytes).
Per question and reading: option scores, attention shares of the last query, evidence coverage (any cell / early-4-layer cells).
Smoke: B0 vs ovo-65 S3 (offline); B3 vs B0 bit for bit while the budget is not yet full (--check_stop chunks)."""
import os, sys, json, time, math, argparse, random, zlib
ap = argparse.ArgumentParser()
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--videos', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--M', type=int, default=8192); ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--nq', type=int, default=128); ap.add_argument('--seed_index', default='r47_seed_index.json')
ap.add_argument('--modes', default='B0,B1,B2'); ap.add_argument('--check_stop', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m38lib import *
import torch, numpy as np, torch.nn.functional as Fn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward as _sdpa
OD = os.path.abspath(args.outdir); os.makedirs(f'{OD}/v', exist_ok=True)
VALL = sorted({x['video_rel'] for x in QALL.values()}); SIDX = json.load(open(args.seed_index))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
if args.videos: vids = args.videos.split(',')
elif args.smoke: vids = [sorted(VALL, key=lambda v: need[v])[0]]
else: vids = assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
MODES = [m for m in args.modes.split(',') if m]
def R4(t): return [round(float(u), 4) for u in t]
def att_(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def group(X, tau=0.7):
    X = Fn.normalize(X.float(), dim=-1); S_ = (X @ X.T) > tau; free = torch.ones(len(X), dtype=torch.bool, device=DEV); out = []
    while free.any():
        i = int(free.nonzero()[0]); mem = free & S_[i]; mem[i] = True; out.append(mem.nonzero().squeeze(1)); free &= ~mem
    return out
def evchunks(x, nC):
    if x.get('ev_a') is None or x.get('ev_b') is None: return []
    a, b = float(x['ev_a']), float(x['ev_b']); e0 = int(math.floor(a))
    evk = [k for k in range(e0, max(e0 + 1, int(math.ceil(b)))) if 0 <= k < nC]
    return evk if evk else [min(nC - 1, max(0, e0))]
NKV = None
@torch.no_grad()
def stream_A(S, seed, ncs=None):
    """S1: m56.stream_A without the per-head accumulator (which does not change the stream); records entries after every chunk."""
    global NKV
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; ids = S['ids']; WN = args.recent
    cache = fwd(S, 0, P, None); NKV = cache.layers[FULL[0]].keys.shape[1]
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
    score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
    isv = torch.zeros(P, dtype=torch.bool, device=DEV); tok = torch.arange(P, device=DEV); H23 = {}; VCc = {}; n1 = []; nr1 = []
    for k in range(nC if ncs is None else ncs):
        a, b = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; VCc[k] = S['VC'].pop(k).cpu(); L = b - a
        kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
        use = torch.cat([use, torch.zeros(L, device=DEV)]); isv = torch.cat([isv, ids[a:b] == VTOK]); tok = torch.cat([tok, torch.arange(a, b, device=DEV)])
        H = CAP['H']; H23[k] = H[23][ids[a:b] == VTOK].clone(); tot = 0
        for li in FULL: tot = tot + att_(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys).sum((0, 1))
        use += tot * ((kind == 2) & (chk != k)).float()
        keep = torch.ones(len(kind), dtype=torch.bool, device=DEV)
        while True:
            rec = kind == 2; rchunks = torch.unique(chk[rec])
            if int(rec.sum()) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); m = rec & (chk == kk); kind[m] = 4; score[m] = use[m]
        while int(keep.sum()) > args.M and bool((kind == 4).any()):
            kk = int(chk[kind == 4].min()); m = (kind == 4) & (chk == kk)
            mi = m.nonzero().squeeze(1); lv = mi[isv[mi]]; uv = use[lv]; Hk = H23.pop(kk); Gr = group(Hk)
            kind[m] = 3; keep[mi] = False
            for g in Gr:
                r = lv[g[uv[g].argmax()]]; kind[r] = 1; keep[r] = True; cnt[r] = len(g); score[r] = uv[g].sum()
        cap_ = max(0, args.M - P - int((kind == 2).sum()) - int(((kind == 4) & keep).sum())); stm = (kind == 1) & keep
        if int(stm.sum()) > cap_:
            si = stm.nonzero().squeeze(1); km = torch.zeros(len(si), dtype=torch.bool, device=DEV); km[score[si].argsort(descending=True)[:cap_]] = True
            keep[si[~km]] = False
        if not bool(keep.all()):
            ki = keep.nonzero().squeeze(1)
            for li in FULL:
                Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, ki]; Lr.values = Lr.values[:, :, ki]
            kind, chk, score, cnt, use, isv, tok = kind[ki], chk[ki], score[ki], cnt[ki], use[ki], isv[ki], tok[ki]
        assert int(kind.eq(3).sum()) == 0 and cache.layers[FULL[0]].keys.shape[2] == len(kind)
        for kk in [c for c in H23 if not bool(((chk == c) & ((kind == 2) | (kind == 4))).any())]: H23.pop(kk)
        assert len(kind) <= args.M
        n1.append(len(kind)); nr1.append(int((kind == 2).sum()))
    return cache, dict(kind=kind, chk=chk, cnt=cnt, isv=isv, tok=tok), VCc, n1, nr1
FAC = {'B0': [1] * 8, 'B1': [2] * 4 + [0] * 4, 'B2': [1] * 4 + [0] * 4, 'B3': [2] * 8}
@torch.no_grad()
def stream_layers(S, mode, seed, VCc, n1, nr1, ncs=None):
    """per-cell streams with a per-layer old-capacity factor (FAC[mode]). Cache per layer = [prefix | old_j | recent]; recent shared.
    Returns cache, per-layer token ids [(NKV, N_j)], stats."""
    torch.manual_seed(seed)
    nC = len(S['spans']) if ncs is None else ncs; P = S['P']; WN = args.recent; NL8 = len(FULL); fac = FAC[mode]
    cache = fwd(S, 0, P, None)
    otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    deficit = [0] * NL8; mism = 0; nev = 0
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        mprev = rchk != k   # recent entries before this chunk (all of rtok so far)
        rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        mrec = torch.cat([torch.ones(len(mprev), dtype=torch.bool, device=DEV), torch.zeros(L, dtype=torch.bool, device=DEV)]); nm_ = int(mrec.sum())
        H = CAP['H']
        for j, li in enumerate(FULL):
            ruse[j] = torch.cat([ruse[j], torch.zeros(NKV, L, device=DEV)], 1)
            a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys)    # (Hq, nq, N_j)
            if nm_:
                o = P + otok[j].shape[1]; ix = o + mrec.nonzero().squeeze(1)
                ruse[j][:, mrec] += a_[:, :, ix].sum(1).view(NKV, -1, nm_).sum(1)
            del a_
        while True:   # same recent-window rule as S1
            rchunks = torch.unique(rchk)
            if len(rtok) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); nf = int((rchk == kk).sum()); assert bool((rchk[:nf] == kk).all())
            for j in range(NL8):
                otok[j] = torch.cat([otok[j], rtok[:nf][None].expand(NKV, -1)], 1); oscr[j] = torch.cat([oscr[j], ruse[j][:, :nf]], 1); ruse[j] = ruse[j][:, nf:]
            rtok = rtok[nf:]; rchk = rchk[nf:]
        nrec = len(rtok); mism += int(nrec != nr1[k]); base = max(0, n1[k] - P - nrec)
        for j, li in enumerate(FULL):
            cap = fac[j] * base; no = otok[j].shape[1]
            if no > cap:
                ki = oscr[j].topk(cap, dim=1).indices.sort(1).values if cap > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV)
                Lr = cache.layers[li]; N_ = Lr.keys.shape[2]
                full = torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), ki + P, torch.arange(P + no, N_, device=DEV)[None].expand(NKV, -1)], 1)
                ix = full[None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
                otok[j] = otok[j].gather(1, ki); oscr[j] = oscr[j].gather(1, ki); nev += 1
            else: deficit[j] += cap - no
            assert cache.layers[li].keys.shape[2] == P + otok[j].shape[1] + nrec
    toks = [torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), otok[j], rtok[None].expand(NKV, -1)], 1) for j in range(NL8)]
    for t in toks: assert bool((t[:, 1:] > t[:, :-1]).all())
    return cache, toks, dict(n_old_per_layer=[int(t.shape[1]) for t in otok], n_entries_per_layer=[int(t.shape[1]) for t in toks],
                             entries_total=int(sum(t.shape[1] for t in toks)), recent_mismatch=mism, n_evict=nev, slack_final=[int(fac[j] * base - otok[j].shape[1]) for j in range(NL8)])
@torch.no_grad()
def prefill_F(S, VCc):
    P = S['P']; cache = fwd(S, 0, P, None); sp = S['spans']; n = len(sp)
    for i in range(0, n, args.block):
        ks = list(range(i, min(i + args.block, n)))
        for k in ks: S['VC'][k] = VCc[k].to(DEV)
        cache = fwd(S, sp[ks[0]][0], sp[ks[-1]][1], cache, ks)
        for k in ks: S['VC'].pop(k, None)
    assert cache.layers[FULL[0]].keys.shape[2] == sp[-1][1]
    return cache
def cpu_full(v):
    V = Vid(v, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return Bc
def gpuS(Bc):
    S = build_gpu(Bc); S['ks'] = Bc['ks']; return S
pre_q, post_q = qprefix()
# ---------------- one SDPA wrapper for every reading (as m56.attn56, no bias) ----------------
BST = {'on': False, 'lab': None, 'out': {}, 'calls': 0}
_oatt = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn65(module, query, key, value, attention_mask, **kw):
    if not (BST['on'] and module.layer_idx in FULL): return _oatt(module, query, key, value, attention_mask, **kw)
    li = module.layer_idx; nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk = query.shape[1], key.shape[1]; rep = Hq // Hk
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    causal = torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > nc + i, float('-inf')); m = causal[None, None]
    sc_ = kw.get('scaling', getattr(module, 'scaling', None)); BST['calls'] += 1
    lab = BST['lab'][li] if BST['lab'] is not None else None             # (Hk, nc) int8: 0 prefix, 1 old, 2 recent, +4 evidence chunk
    if lab is not None:
        ev, old, rc = [], [], []
        for g in range(Hk):
            s = (query[0, g * rep:(g + 1) * rep, -1].float() @ key[0, g].float().T) * sc_ + m[0, 0, -1].float()[None]
            a = torch.softmax(s, -1)[:, :nc]; lg = lab[g]
            ev.append((a * (lg >= 4)).sum(-1)); old.append((a * ((lg % 4) == 1)).sum(-1)); rc.append((a * ((lg % 4) == 2)).sum(-1)); del s, a
        BST['out'][li] = (torch.cat(ev), torch.cat(old), torch.cat(rc))
    return _sdpa(module, query, key, value, m, dropout=0.0, scaling=sc_, is_causal=False)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn65
@torch.no_grad()
def read(cache, mp, sid, lab=None):
    """answer pass; returns option scores, attention shares, last-token vectors (8 attention outputs, 32 block outputs, final normed)."""
    st = lin_states(cache); orig = kv_of(cache)
    BST.update(on=True, lab=lab, out={}, calls=0); ST['cap'] = {}
    try:
        L = len(sid); e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        hn = out.last_hidden_state[0, -1]; lg = lscore(hn).cpu(); assert BST['calls'] == len(FULL), BST['calls']
        Cp = ST['cap']
        vec = dict(attn=torch.stack([Cp[('attn', li)][-1] for li in FULL]).float().cpu(), block=torch.stack([Cp[('block', i)][-1] for i in range(NL)]).float().cpu(), fin=hn.float().cpu())
        sh = {k: [[round(float(t[h]), 5) for h in range(len(t))] for t in v] for k, v in BST['out'].items()}
    finally:
        BST.update(on=False, lab=None); ST['cap'] = None; set_kv(cache, orig); set_lin(cache, st)
    return lg, sh, vec
def cosd(a, b): return R4(1 - Fn.cosine_similarity(a, b, dim=-1))
def one_video(v, Bc):
    t0 = time.time(); S = gpuS(Bc); nC = len(S['spans']); P = S['P']
    seed = 0 * 100003 + int(SIDX[v]); qs = qof(v)
    if args.smoke: qs = qs[:args.smoke]
    kidv = kid_of(S); RES = {i: {} for i in qs}; VST = {}; tim = {}; CST = {}
    def prep(ncs):
        nck = nC if ncs is None else ncs; mp = maxpos(S, nck - 1); N = S['spans'][nck - 1][1]; Q = {}
        for i in qs:
            x = QALL[i]; evk = [k for k in evchunks(x, nC) if k < nck] if x.get('ev_a') is not None else []
            evpos = torch.cat([torch.arange(*S['spans'][k], device=DEV) for k in evk]) if evk else torch.zeros(0, dtype=torch.long, device=DEV)
            Q[i] = dict(sid=suffix(x, post_q), evk=evk, evpos=evpos)
        return mp, N, Q
    def answer(name, cache, toks, rs, mp, N, Q, out):
        """toks: per layer (NKV, N_j) token ids of the cache entries."""
        lb0 = torch.zeros(N, dtype=torch.int8, device=DEV); lb0[P:rs] = 1; lb0[rs:] = 2
        for i in qs:
            lb = lb0.clone(); lb[Q[i]['evpos']] += 4
            lg, sh, vec = read(cache, mp, Q[i]['sid'], lab={li: lb[toks[j]] for j, li in enumerate(FULL)})
            out[i][name] = dict(lg=R4(lg), sh=sh)
        torch.cuda.empty_cache()
    def cov_stats(name, toks, rs, Q, out):
        Nold = rs - P; B = torch.zeros(len(FULL), NKV, Nold, dtype=torch.bool, device=DEV)
        for j, t in enumerate(toks):
            o = t[(t >= P) & (t < rs)].view(NKV, -1)
            if o.numel(): B[j].scatter_(1, o - P, True)
        anyc = B.any(0).any(0); anye = B[:4].any(0).any(0)
        VST[name] = dict(cover_any=round(float(anyc.float().mean()), 5), cover_early=round(float(anye.float().mean()), 5), n_old_per_layer=[int(B[j].sum(1).max()) for j in range(len(FULL))])
        for i in qs:
            ep = Q[i]['evpos']; eo = ep[ep < rs]
            out[i].setdefault('cov', {})[name] = None if len(eo) == 0 else dict(n_ev_old=len(eo), ev_tok_any=round(float(anyc[eo - P].float().mean()), 4),
                ev_tok_early=round(float(anye[eo - P].float().mean()), 4), ev_frac_per_cell=round(float(B[:, :, eo - P].float().mean()), 4))
        del B
    def run_all(ncs, modes, out):
        mp, N, Q = prep(ncs)
        t1 = time.time(); cA, meta, VCc, n1, nr1 = stream_A(S, seed, ncs); tim['S1_stream' if ncs is None else 'chk_S1'] = round(time.time() - t1, 1)
        tokA = meta['tok']; kind = meta['kind']; rec = tokA[kind == 2]; rs = int(rec.min()); assert bool((rec == torch.arange(rs, N, device=DEV)).all())
        tA = [tokA[None].expand(NKV, -1)] * len(FULL)
        answer('S1', cA, tA, rs, mp, N, Q, out)
        if ncs is None: cov_stats('S1', tA, rs, Q, out)
        nA = len(tokA); del cA; torch.cuda.empty_cache()
        for m in modes:
            t1 = time.time(); cc, toks, st = stream_layers(S, m, seed, VCc, n1, nr1, ncs); tim[f'{m}_stream' if ncs is None else f'chk_{m}'] = round(time.time() - t1, 1)
            answer(m, cc, toks, rs, mp, N, Q, out)
            if ncs is None: cov_stats(m, toks, rs, Q, out); CST[m] = dict(st, nA=nA)
            del cc, toks; torch.cuda.empty_cache()
            print('  ', v, m, tim, st, flush=True)
        return Q, rs, VCc
    if args.check_stop:
        CHK = {i: {} for i in qs}; run_all(args.check_stop, ['B0', 'B3'], CHK)
        for i in qs: print('SMOKE check_stop', args.check_stop, 'q', i, 'B3 vs B0 max|dlg|', max(abs(x - y) for x, y in zip(CHK[i]['B3']['lg'], CHK[i]['B0']['lg'])), flush=True)
    Q, rs, VCc = run_all(None, MODES, RES)
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, evk=[Q[i]['evk'][0], Q[i]['evk'][-1]] if Q[i]['evk'] else None,
                 cov=RES[i].pop('cov'), R=RES[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, rs=rs, stats=VST, cell_stream=CST, sec=tim, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), sec_total=round(time.time() - t0, 1), smoke=args.smoke)
    f = f'{OD}/v/{v}.jsonl'
    with open(f + '.tmp', 'w') as fo:
        for r_ in rows: fo.write(json.dumps(r_) + '\n')
        fo.write(json.dumps(vrow) + '\n')
    os.replace(f + '.tmp', f)
    print(v, 'chunks', nC, 'times', tim, flush=True)
    del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
from concurrent.futures import ThreadPoolExecutor
todo = [v for v in vids if not os.path.exists(f'{OD}/v/{v}.jsonl')]
EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(cpu_full, todo[0])} if todo else {}
for j, v in enumerate(todo):
    Bc = fut.pop(v).result()
    if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(cpu_full, todo[j + 1])
    one_video(v, Bc); del Bc
print('ALL_DONE', flush=True)
