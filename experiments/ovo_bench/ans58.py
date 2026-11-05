"""ovo-58 phase 2. Per video: store A stream exactly as mech51.stream_A (same seed index). When the stream reaches the first evidence
chunk of a question (before writing it), the cache is forked (full-attention KV + DeltaNet state saved), the evidence chunks are run
through the whole LM with their visual tokens replaced by one of the conditions, the KV they write is copied out, and the cache is
restored. Text tokens of the chunks (time text, vision start/end) are always the real ones. Conditions:
  real    real vision features (reference; same fork procedure)
  own     this video's network decoded at the evidence (second, row, col)
  donor   another video's network decoded at the same (second, row, col)
  shuf    this video's network decoded at a random span (>=30 s away, mech51 randspans r0) placed at the evidence chunks
  uniform byte-matched raw store: uniform 1-in-(N/nkeep) token subset kept; missing tokens = spatially nearest kept token of the same second
  mean    this video's mean feature everywhere (no visual content)
  stream  the KV the A stream itself wrote for the evidence chunks (= ovo-51 'add A ev'; check)
Answer pass for every condition: A's final cache + that evidence block (same order, same token count), as mech51 'add A ev'."""
import os, sys, json, time, math, argparse, random
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', default='data/qsel51.json'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--videos', default=''); ap.add_argument('--maxq', type=int, default=0)
ap.add_argument('--M', type=int, default=8192); ap.add_argument('--recent', type=int, default=1024); ap.add_argument('--nq', type=int, default=128)
ap.add_argument('--seed_index', default='r47_seed_index.json'); ap.add_argument('--nets', default='results/r58/nets')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m38lib import *
from inr58lib import *
import torch, numpy as np, torch.nn.functional as Fn
OUT = os.path.abspath(args.out); NETD = os.path.abspath(args.nets)
SEL = json.load(open(args.qsel)); QS = {int(k): v for k, v in SEL['q'].items()}; VALL = SEL['videos']; SIDX = json.load(open(args.seed_index))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
vids = args.videos.split(',') if args.videos else assign[args.part]
byl = sorted(VALL, key=lambda v: (need[v], v)); DONOR = {v: (byl[j + 1] if j + 1 < len(byl) else byl[j - 1]) for j, v in enumerate(byl)}
qof = lambda v: sorted(i for i in QS if QALL[i]['video_rel'] == v)
DONE = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: DONE.add(json.loads(l)['id'])
        except Exception: pass
fo = open(OUT, 'a')
def R4(t): return [[round(float(u), 4) for u in r] for r in t] if t.dim() == 2 else [round(float(u), 4) for u in t]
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
def stream_A(S, grab, seed, hook):
    """mech51.stream_A unchanged except hook(k, cache) called before chunk k is written (must leave cache unchanged)."""
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; ids = S['ids']; WN = args.recent
    cache = fwd(S, 0, P, None)
    kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
    score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
    isv = torch.zeros(P, dtype=torch.bool, device=DEV); tok = torch.arange(P, device=DEV); H23 = {}; G = {}
    for k in range(nC):
        a, b = S['spans'][k]; hook(k, cache); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k); L = b - a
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
    return cache, dict(kind=kind, chk=chk, cnt=cnt, isv=isv, tok=tok), G
def cpu_full(v):
    V = Vid(v, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return Bc
pre_q, post_q = qprefix()
def masses(att, sets):
    m = att['mean']
    return {n: [[round(float(u), 5) for u in r] for r in m[:, :, ks].sum(-1)] for n, ks in sets.items()}
def with_kv(cache, newkv, fn):
    orig = kv_of(cache); set_kv(cache, newkv)
    try: return fn()
    finally: set_kv(cache, orig)
def catkv(base, extra):
    return {li: (torch.cat([base[li][0], extra[j][0].to(DEV)], 2), torch.cat([base[li][1], extra[j][1].to(DEV)], 2)) for j, li in enumerate(FULL)}
def chunks_kv_A(G, ks): return [(torch.cat([G[k][j][0] for k in ks], 2), torch.cat([G[k][j][1] for k in ks], 2)) for j in range(len(FULL))]
def kid_chunks(S, ks): return torch.cat([torch.full((S['spans'][k][1] - S['spans'][k][0],), k, dtype=torch.long, device=DEV) for k in ks])
CONDS = ['real', 'own', 'donor', 'shuf', 'uniform', 'uniform_mean', 'mean']
def one_video(v, Bc):
    qs = [i for i in qof(v) if i not in DONE]
    if args.maxq: qs = qs[:args.maxq]
    if not qs: return
    t0 = time.time(); S = build_gpu(Bc); S['ks'] = Bc['ks']; assert S['post'] == post_q; nC = len(S['spans']); mp = maxpos(S, nC - 1)
    g = S['grid']; hm, wm = int(g[0][1]) // 2, int(g[0][2]) // 2; n = hm * wm
    own, dO = load_net(f'{NETD}/{v}.pt', DEV); vd = DONOR[v]; don, dD = load_net(f'{NETD}/{vd}.pt', DEV)
    assert (dO['hm'], dO['wm'], dO['nC']) == (hm, wm, nC); nCd = dD['nC']
    nkeep = own.nbytes_fp16() // (4096 * 2); kept = uniform_kept(nC * n, nkeep).to(DEV)
    plan = {}
    for i in qs:
        x = QALL[i]; evk = evchunks(x, nC); plan[i] = (evk, randspans(x, evk, nC))
    starts = {}
    for i, (evk, rs) in plan.items(): starts.setdefault(evk[0], []).append(i)
    grab = set(k for evk, rs in plan.values() for k in evk)
    FK = {}; COS = {}; tfork = [0.0]
    def feats(cond, k, j, i):
        if cond == 'real': return vis(S, k)
        if cond == 'own': return decode(own, coords(k, hm, wm, DEV))
        if cond == 'donor': return decode(don, coords(k % nCd, hm, wm, DEV))
        if cond == 'shuf': return decode(own, coords(plan[i][1][0][j], hm, wm, DEV))
        if cond == 'uniform':
            kl = kept[(kept >= k * n) & (kept < (k + 1) * n)] - k * n; assert len(kl) > 0; return subset_fill(vis(S, k), kl, hm, wm)
        if cond == 'uniform_mean':
            kl = kept[(kept >= k * n) & (kept < (k + 1) * n)] - k * n; f = own.mu[None].expand(n, -1).to(torch.bfloat16).clone(); f[kl] = vis(S, k)[kl]; return f
        if cond == 'mean': return own.mu[None].expand(n, -1).to(torch.bfloat16).contiguous()
    @torch.no_grad()
    def hook(k, cache):
        if k not in starts: return
        t1 = time.time(); CAP['on'] = False
        for i in starts[k]:
            evk = plan[i][0]; real = {kk: vis(S, kk).clone() for kk in evk}
            for cond in CONDS:
                key = (i, cond) if cond == 'shuf' else (tuple(evk), cond)
                if key in FK: continue
                orig = kv_of(cache); st = lin_states(cache); cs = []
                for j, kk in enumerate(evk):
                    f = feats(cond, kk, j, i); assert f.shape == real[kk].shape, (cond, f.shape, real[kk].shape)
                    cs.append((float(Fn.cosine_similarity(f.float(), real[kk].float(), -1).mean()), float(Fn.cosine_similarity(f.float() - own.mu, real[kk].float() - own.mu, -1).mean())))
                    S['VC'][kk] = f; a, b = S['spans'][kk]; c2 = fwd(S, a, b, cache, [kk]); assert c2 is cache
                Lt = sum(S['spans'][kk][1] - S['spans'][kk][0] for kk in evk)
                FK[key] = [(cache.layers[li].keys[:, :, -Lt:].cpu(), cache.layers[li].values[:, :, -Lt:].cpu()) for li in FULL]
                COS[key] = [float(np.mean([u[0] for u in cs])), float(np.mean([u[1] for u in cs]))]; set_kv(cache, orig); set_lin(cache, st)
                for kk in evk: S['VC'][kk] = real[kk]
        tfork[0] += time.time() - t1
    cA, meta, G = stream_A(S, grab, int(SIDX[v]), hook); tA = time.time() - t0
    kidA = torch.where(meta['chk'] < 0, torch.full_like(meta['chk'], nC), meta['chk']); kvA = kv_of(cA)
    for i in qs:
        t1 = time.time(); x = QALL[i]; sid = suffix(x, post_q); evk, rs = plan[i]
        sets = dict(ev=evk, prefix=[nC], suffix=[nC + 1]); ATTd = lambda kid: dict(kid=kid, nseg=nC + 1)
        rA = apass(cA, mp, sid, lens=True, att=dict(kid=kidA, nseg=nC + 1)); conds = {}
        kk = torch.cat([kidA, kid_chunks(S, evk)])
        for cond in CONDS + ['stream']:
            ev = chunks_kv_A(G, evk) if cond == 'stream' else FK[(i, cond) if cond == 'shuf' else (tuple(evk), cond)]
            r = with_kv(cA, catkv(kvA, ev), lambda: apass(cA, mp, sid, lens=True, att=ATTd(kk)))
            conds[cond] = dict(lg=R4(r['lg']), lens=R4(r['lens'][[15, 19, 23]]), mass=masses(r['att'], sets),
                               cos=None if cond == 'stream' else COS[(i, cond) if cond == 'shuf' else (tuple(evk), cond)])
            del r
        evset = torch.tensor(evk, device=DEV); inA = torch.isin(meta['chk'], evset)
        row = dict(id=i, video=v, donor=vd, grp=QS[i]['grp'], task=QS[i]['task'], gt=x['gt'], nC=nC, evk=[evk[0], evk[-1]], nev=len(evk), shuf=[rs[0][0], rs[0][-1]],
                   ev_entries_A=int(inA.sum()), nA=len(meta['chk']), lgA=R4(rA['lg']), lensA=R4(rA['lens'][[15, 19, 23]]), massA=masses(rA['att'], sets),
                   conds=conds, sec_stream=round(tA, 1), sec_fork_total=round(tfork[0], 1), net_bytes=own.nbytes_fp16(), nkeep=int(nkeep))
        row['sec_q'] = round(time.time() - t1, 1); fo.write(json.dumps(row) + '\n'); fo.flush()
        print('  q', i, QS[i]['grp'], 'A', int(rA['lg'].argmax()) == x['gt'], ' '.join(f"{c}:{int(np.argmax(conds[c]['lg'])) == x['gt']:d}/{conds[c]['cos'] if conds[c]['cos'] is None else round(conds[c]['cos'][1], 3)}" for c in conds), 'sec', row['sec_q'], flush=True)
        del rA; torch.cuda.empty_cache()
    print(v, 'chunks', nC, 'stream s', round(tA, 1), 'fork s', round(tfork[0], 1), 'total s', round(time.time() - t0, 1), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    del cA, S, G, kvA, FK, own, don; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
todo = [v for v in vids if [i for i in qof(v) if i not in DONE]]
print('part', args.part, 'videos', todo, flush=True)
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = EX.submit(cpu_full, todo[0]) if todo else None
for j, v in enumerate(todo):
    Bc = fut.result(); fut = EX.submit(cpu_full, todo[j + 1]) if j + 1 < len(todo) else None
    one_video(v, Bc); del Bc
print('ALL_DONE', flush=True)
