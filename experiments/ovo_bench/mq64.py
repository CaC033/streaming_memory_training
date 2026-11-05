"""ovo-64 (2026-11-04) clean-encoded evidence inside the bounded store (mechanism check with annotated evidence, not a method).
ovo-51 questions (store A wrong / full KV right = lost; both right = control), 20 videos. Per video one store A stream (copied from
mech51.py = ovo_stream6 store branch, M 8192, recent 1024, nq 128, same seeds) and one full-KV block prefill (normaliser, in-run groups).
Answer readings on A (same stream, same suffix, same concatenation order store + added):
  a  A as is
  b  A's retained entries of evidence chunks replaced in place by the clean-encoded K/V of the same tokens (clean = prefix + evidence
     chunks only, own timestamps; keys taken before rotary encoding and rotated at the entries' original positions; values as is)
  b0 identity: same entries replaced by A's own write-time K/V (must equal a bit for bit)
  c  all evidence-chunk tokens added back with A's write-time K/V (ovo-51 'add A ev')
  d  all evidence-chunk tokens added back with clean-encoded K/V (rotated at the original positions)
  e  random same-length span of the same video (>= 30 s from the evidence), its frames shown at the evidence slots (same timestamps),
     clean-encoded, added at the evidence positions;  f  another video's frames at the evidence slots, clean-encoded, added at the evidence positions
Attention mass of the suffix on A's own evidence entries and on the added tokens."""
import os, sys, json, time, math, argparse, random
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--smoke_video', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--M', type=int, default=8192); ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--nq', type=int, default=128); ap.add_argument('--seed_index', default='r47_seed_index.json')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m38lib import *
import torch, numpy as np, torch.nn.functional as Fn
OUT = os.path.abspath(args.out); OD = os.path.dirname(OUT); NPZ = f'{OD}/npz'; os.makedirs(NPZ, exist_ok=True)
SEL = json.load(open(args.qsel)); QS = {int(k): v for k, v in SEL['q'].items()}; VALL = SEL['videos']; SIDX = json.load(open(args.seed_index))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
VNC = dict(need)
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
vids = assign[args.part] if not args.smoke else [args.smoke_video or sorted(VALL, key=lambda v: need[v])[0]]
qof = lambda v: sorted(i for i in QS if QALL[i]['video_rel'] == v)
DONE = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: DONE.add(json.loads(l)['id'])
        except Exception: pass
fo = open(OUT, 'a')
def R4(t): return [round(float(u), 4) for u in t]
INF = 10 ** 9
def att_(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def group(X, tau=0.7):
    X = Fn.normalize(X.float(), dim=-1); S_ = (X @ X.T) > tau; free = torch.ones(len(X), dtype=torch.bool, device=DEV); out = []
    while free.any():
        i = int(free.nonzero()[0]); mem = free & S_[i]; mem[i] = True; out.append(mem.nonzero().squeeze(1)); free &= ~mem
    return out
def evchunks(x, nC):
    a, b = float(x['ev_a']), float(x['ev_b']); e0 = int(math.floor(a))
    evk = [k for k in range(e0, max(e0 + 1, int(math.ceil(b)))) if 0 <= k < nC]
    return evk if evk else [min(nC - 1, max(0, e0))]
def randspans(x, evk, nC, nd=2):
    n = len(evk); rg = random.Random(int(x['id']) * 7919 + 1)
    ok = [s for s in range(0, nC - n - 15) if s + n <= evk[0] - 30 or s >= evk[-1] + 31]
    return [list(range(s, s + n)) for s in rg.sample(ok, nd)]
@torch.no_grad()
def stream_A(S, grab, seed):
    """store A stream (dump_kv.py store branch). Returns cache, per-entry meta, grabbed own-chunk KV {k: [(K, V) per FULL]}, vision feats (cpu)."""
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; ids = S['ids']; WN = args.recent
    cache = fwd(S, 0, P, None)
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
    score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
    isv = torch.zeros(P, dtype=torch.bool, device=DEV); tok = torch.arange(P, device=DEV); H23 = {}; G = {}; VCc = {}
    for k in range(nC):
        a, b = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; VCc[k] = S['VC'].pop(k).cpu(); L = b - a
        if k in grab: G[k] = [(cache.layers[li].keys[:, :, -L:].cpu(), cache.layers[li].values[:, :, -L:].cpu()) for li in FULL]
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
    return cache, dict(kind=kind, chk=chk, cnt=cnt, isv=isv, tok=tok), G, VCc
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

KC = dict(on=False, off={}, lo=0, hi=0, buf={})
def _hk(li):
    def h(mod, inp, out):
        if not KC['on']: return None
        o = out.detach().reshape(-1, *out.shape[-2:]); n = o.shape[0]; a = KC['off'].get(li, 0); KC['off'][li] = a + n
        lo, hi = max(KC['lo'], a), min(KC['hi'], a + n)
        if lo < hi: KC['buf'].setdefault(li, []).append((lo, o[lo - a:hi - a].clone()))
        return None
    return h
for _li in FULL: lm.layers[_li].self_attn.k_norm.register_forward_hook(_hk(_li))
@torch.no_grad()
def clean(Sc):
    """prefill prefix + chunks with capture of pre-rotary keys of the chunk tokens -> (cache, mp, {li: Kpre (N, Hk, d)}, {li: V (1, Hk, N, d)})"""
    lo, hi = Sc['spans'][0][0], Sc['spans'][-1][1]; KC.update(on=True, off={}, lo=lo, hi=hi, buf={})
    try: cache, mp = prefill(Sc, args.block)
    finally: KC['on'] = False
    K = {}
    for li in FULL:
        parts = sorted(KC['buf'][li], key=lambda t: t[0]); K[li] = torch.cat([p for _, p in parts], 0); assert K[li].shape[0] == hi - lo
    KC['buf'] = {}; Vv = {li: cache.layers[li].values[:, :, lo:hi].clone() for li in FULL}
    return cache, mp, K, Vv
def rope_k(kpre, pos):   # (N, Hk, d), pos (3, 1, N) -> (1, Hk, N, d)
    k = kpre.transpose(0, 1)[None]; cos, sin = lm.rotary_emb(k, pos); _, kr = apply_rotary_pos_emb(k, k, cos, sin); return kr
def ndig(k): return len(str(int(k)))
def randspan(x, evk, nC):
    n = len(evk); rg = random.Random(int(x['id']) * 7919 + 64); dg = [ndig(k) for k in evk]
    ok = [s for s in range(0, nC - n - 15) if (s + n <= evk[0] - 30 or s >= evk[-1] + 31)]
    return list(range(s, s + n)) if (ok and (s := rg.choice(ok)) is not None) else None
import glob as _g
LGF51 = {}
for _f in _g.glob(f'{B}/results/r51/p*.jsonl'):
    for _l in open(_f): _d = json.loads(_l); LGF51[_d['id']] = _d['lgF']
BIGV = {v for v in VALL if need[v] > 3300}
def cpu_full(v):
    V = Vid(v, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return V, Bc
pre_q, post_q = qprefix()
def with_kv(cache, newkv, fn):
    orig = kv_of(cache); set_kv(cache, newkv)
    try: return fn()
    finally: set_kv(cache, orig)
def catkv(base, extra):   # extra {li: (K, V)} on GPU
    return {li: (torch.cat([base[li][0], extra[li][0]], 2), torch.cat([base[li][1], extra[li][1]], 2)) for li in FULL}
def one_video(v, VB):
    V, Bc = VB; qs = [i for i in qof(v) if i not in DONE]
    if args.smoke: qs = sorted(qs, key=lambda i: (QS[i]['grp'] == 'control', i))[:args.smoke]
    t0 = time.time(); S = build_gpu(Bc); S['ks'] = Bc['ks']; assert S['post'] == post_q; nC = len(S['spans']); mp = maxpos(S, nC - 1); sp = S['spans']
    i0 = VALL.index(v); cand = [VALL[(i0 + j) % len(VALL)] for j in range(1, len(VALL))]
    plan = {i: evchunks(QALL[i], nC) for i in qs}; grab = set(k for e in plan.values() for k in e)
    cA, meta, G, VCc = stream_A(S, grab, int(SIDX[v])); tA = time.time() - t0
    if torch.cuda.get_device_properties(0).total_memory > 60e9 or v not in BIGV:
        cF = prefill_F(S, VCc); del VCc; tF = time.time() - t0 - tA; Fsrc = 'this run'
        lgF = {i: R4(apass(cF, mp, suffix(QALL[i], post_q))['lg']) for i in qs}; del cF; torch.cuda.empty_cache()
    else:   # full KV does not fit on this card: take the full-KV scores of ovo-51 (same code), used only for grouping / normaliser
        del VCc; tF = 0.0; Fsrc = 'ovo-51'; lgF = {i: LGF51[i] for i in qs}
    if args.smoke: print('MEM after stream + full KV GB %.1f (peak %.1f); A entries %d' % (torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9, len(meta['chk'])), flush=True)
    kvA = kv_of(cA); NA = len(meta['chk'])
    kidA = torch.where(meta['chk'] < 0, torch.full_like(meta['chk'], nC), meta['chk'])
    for i in qs:
        t1 = time.time(); x = QALL[i]; sid = suffix(x, post_q); evk = plan[i]; evs = set(evk)
        ea, eb = sp[evk[0]][0], sp[evk[-1]][1]; posE = S['pos'][:, :, ea:eb]; lensF = [sp[k][1] - sp[k][0] for k in evk]; idsF = S['ids'][ea:eb]
        kidAdd = torch.cat([kidA, torch.full((eb - ea,), nC + 1, dtype=torch.long, device=DEV)])
        att0 = dict(kid=kidA, nseg=nC + 2); attX = dict(kid=kidAdd, nseg=nC + 2)
        inA = torch.isin(meta['chk'], torch.tensor(evk, device=DEV)); idxA = inA.nonzero().squeeze(1); tokE = meta['tok'][idxA]
        cond = {}
        def rec(name, r):
            d = dict(lg=R4(r['lg']))
            if 'att' in r:
                m = r['att']['mean']; d['m_ev'] = round(float(m[:, :, evk].sum(-1)[[3, 4, 5]].mean()), 5); d['m_add'] = round(float(m[:, :, nC + 1][[3, 4, 5]].mean()), 5)
                d['m_ev_heads'] = round(float(m[:, :, evk].sum(-1).mean()), 5); d['m_add_all'] = round(float(m[:, :, nC + 1].mean()), 5)
            cond[name] = d
        rec('a', apass(cA, mp, sid, att=att0))
        # (b0) identity / (b) clean content in the retained entries (in place)
        def swap_entries(newK, newV, name):
            old = {}
            for li in FULL:
                Lr = cA.layers[li]; old[li] = (Lr.keys[:, :, idxA].clone(), Lr.values[:, :, idxA].clone()); Lr.keys[:, :, idxA] = newK[li]; Lr.values[:, :, idxA] = newV[li]
            try: rec(name, apass(cA, mp, sid, att=att0))
            finally:
                for li in FULL: cA.layers[li].keys[:, :, idxA] = old[li][0]; cA.layers[li].values[:, :, idxA] = old[li][1]
        rel = {k: None for k in evk}
        if len(idxA):
            jj = [FULL.index(li) for li in FULL]; ownK, ownV = {}, {}
            for li in FULL:
                j = FULL.index(li); kc = meta['chk'][idxA].tolist(); off = (tokE - torch.tensor([sp[k][0] for k in kc], device=DEV)).tolist()
                ownK[li] = torch.stack([G[k][j][0][0, :, o] for k, o in zip(kc, off)], 1)[None].to(DEV); ownV[li] = torch.stack([G[k][j][1][0, :, o] for k, o in zip(kc, off)], 1)[None].to(DEV)
            swap_entries(ownK, ownV, 'b0'); del ownK, ownV
        # (c) A's own write-time evidence KV added back
        addA = {li: (torch.cat([G[k][FULL.index(li)][0] for k in evk], 2).to(DEV), torch.cat([G[k][FULL.index(li)][1] for k in evk], 2).to(DEV)) for li in FULL}
        rec('c', with_kv(cA, catkv(kvA, addA), lambda: apass(cA, mp, sid, att=attX))); del addA
        donor = next(u for u in cand if VNC[u] > max(evk)); rks = randspan(x, evk, nC); info = dict(dropped={}, base={})
        for nm in ('own', 'rand', 'other'):
            if nm == 'rand' and rks is None: info['dropped'][nm] = 'no span'; continue
            kk = rks if nm == 'rand' else evk
            fr = V.frames(kk) if nm != 'other' else (lambda D: D.frames([k % D.nC for k in kk]))(Vid(donor, wh=(V.W, V.H)))
            Sc = build(fr, evk, nC); spc = Sc['spans']; lensC = [e - s for s, e in spc]   # all sources shown at the evidence slots (same timestamps)
            if lensC != lensF: info['dropped'][nm] = 'chunk token counts differ'; del Sc; continue
            idsC = Sc['ids'][spc[0][0]:spc[-1][1]]
            if not bool(((idsC == VTOK) == (idsF == VTOK)).all()): info['dropped'][nm] = 'visual token layout differs'; del Sc; continue
            info[f'ids_diff_{nm}'] = int((idsC != idsF).sum())
            cc, mpc, Kp, Vv = clean(Sc); info['base'][nm] = R4(apass(cc, mpc, sid)['lg'])
            if nm == 'own' and i == qs[0]:
                print('CHECK clean key rebuild max diff', max(float((rope_k(Kp[li], Sc['pos'][:, :, spc[0][0]:spc[-1][1]]) - cc.layers[li].keys[:, :, spc[0][0]:spc[-1][1]]).abs().max()) for li in FULL), flush=True)
            del cc
            addX = {li: (rope_k(Kp[li], posE), Vv[li]) for li in FULL}
            rec({'own': 'd', 'rand': 'e', 'other': 'f'}[nm], with_kv(cA, catkv(kvA, addX), lambda: apass(cA, mp, sid, att=attX)))
            if nm == 'own' and len(idxA):
                rows_ = (tokE - ea)
                swap_entries({li: addX[li][0][:, :, rows_] for li in FULL}, {li: addX[li][1][:, :, rows_] for li in FULL}, 'b')
            del addX, Kp, Vv, Sc; torch.cuda.empty_cache()
        if 'b0' in cond and i in qs[:2]: print('CHECK', i, 'b0 equal a', cond['b0']['lg'] == cond['a']['lg'], cond['a']['lg'], cond['b0']['lg'], flush=True)
        row = dict(id=i, video=v, grp=QS[i]['grp'], task=x['task'], gt=x['gt'], nC=nC, evk=[evk[0], evk[-1]], rks=[rks[0], rks[-1]] if rks else None, donor=donor,
                   ev_tok=int(eb - ea), ev_entries_A=int(len(idxA)), ev_members_A=int(meta['cnt'][idxA].sum()) if len(idxA) else 0, nA=NA, lgF=lgF[i], base=info['base'],
                   F_source=Fsrc, dropped=info['dropped'], ids_diff={n: info.get(f'ids_diff_{n}') for n in ('own', 'rand', 'other')}, cond=cond, sec_stream=round(tA, 1), sec_prefill=round(tF, 1),
                   sec_q=round(time.time() - t1, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush()
        if args.smoke: print('q', i, QS[i]['grp'], 'ev tok', eb - ea, 'entries', len(idxA), 'sec', row['sec_q'], 'dropped', info['dropped'], {k: int(np.argmax(d['lg']) == x['gt']) for k, d in cond.items()}, flush=True)
    print(v, 'chunks', nC, 'stream s', round(tA, 1), 'prefill s', round(tF, 1), 'total s', round(time.time() - t0, 1), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    del cA, S, G, kvA; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
vids = [v for v in vids if [i for i in qof(v) if i not in DONE]]
print('part', args.part, 'videos', vids, flush=True)
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {vids[0]: EX.submit(cpu_full, vids[0])} if vids else {}
for j, v in enumerate(vids):
    VB = fut.pop(v).result()
    if j + 1 < len(vids): fut[vids[j + 1]] = EX.submit(cpu_full, vids[j + 1])
    oom = False
    try: one_video(v, VB)
    except torch.cuda.OutOfMemoryError: oom = True
    del VB
    if oom:
        import gc; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); print('OOM_SKIP', v, flush=True)
print('ALL_DONE', flush=True)
