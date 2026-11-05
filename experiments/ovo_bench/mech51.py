"""ovo-51 (2026-11-03): where the 'memory lost' gap (store A wrong, full KV right) sits inside Qwen3.5-9B on LVBench.
prereg reports/_51_PREREG_lost_memory_mechanism.md. Per video (all LVBench questions are at video end):
  A  store A stream, copied from kvcodec/dump_kv.py (= ovo_stream6 --cond store --score use --buckets 0, M 8192, recent 1024, nq 128);
     while streaming, the KV each chunk wrote (before any eviction) is copied out for evidence chunks and random control spans.
  F  full KV, block prefill as m38lib (reusing the stream's vision features).
Per selected question: base passes A / F / Q (question only) with logit lens and per-head chunk attention mass, then interventions on the
A answer pass: F->A patches (attention outputs per layer / groups, DeltaNet state, linear-attention outputs, all components), donor
(previous video of the part, its full KV with the same suffix) -> A, A->F, A selection with F content, and KV add-back (F evidence,
A's own evidence, two random spans from F and from A)."""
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
OUT = os.path.abspath(args.out); OD = os.path.dirname(OUT); NPZ = f'{OD}/npz'; DON = f'{OD}/donor'; os.makedirs(NPZ, exist_ok=True); os.makedirs(DON, exist_ok=True)
SEL = json.load(open(args.qsel)); QS = {int(k): v for k, v in SEL['q'].items()}; VALL = SEL['videos']; SIDX = json.load(open(args.seed_index))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
vids = assign[args.part] if not args.smoke else [args.smoke_video or sorted(VALL, key=lambda v: need[v])[0]]
qof = lambda v: sorted(i for i in QS if QALL[i]['video_rel'] == v)
if args.smoke:
    _o = sorted(VALL, key=lambda v: need[v]); DONOR = {vids[0]: _o[1] if _o[0] == vids[0] else _o[0]}
else:
    DONOR = {v: vids[(j - 1) % len(vids)] for j, v in enumerate(vids)} if len(vids) > 1 else {vids[0]: VALL[(VALL.index(vids[0]) + 1) % len(VALL)]}
DONE = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: DONE.add(json.loads(l)['id'])
        except Exception: pass
fo = open(OUT, 'a')
def R4(t): return [[round(float(u), 4) for u in r] for r in t] if t.dim() == 2 else [round(float(u), 4) for u in t]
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
def cpu_full(v):
    V = Vid(v, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return Bc
def gpuS(Bc):
    S = build_gpu(Bc); S['ks'] = Bc['ks']; assert S['post'] == post_q; return S
pre_q, post_q = qprefix(); cq, mpq = prefill_q(pre_q)
LG = [LIN[i:i + 6] for i in range(0, len(LIN), 6)]
ATT = [('attn', i) for i in FULL]; LINK = [('lin', i) for i in LIN]; MLPK = [('mlp', i) for i in range(NL)]
AGR = {'3-11': [3, 7, 11], '15-23': [15, 19, 23], '27-31': [27, 31]}
def P_(src, keys): return {k: src['cap'][k] for k in keys}
def masses(att, sets):
    m = att['mean']   # (8, Hq, nseg+1)
    return {n: [[round(float(u), 5) for u in r] for r in m[:, :, ks].sum(-1)] for n, ks in sets.items()}
def with_kv(cache, newkv, fn):
    orig = kv_of(cache); set_kv(cache, newkv)
    try: return fn()
    finally: set_kv(cache, orig)
def catkv(base, extra):
    return {li: (torch.cat([base[li][0], extra[j][0].to(DEV)], 2), torch.cat([base[li][1], extra[j][1].to(DEV)], 2)) for j, li in enumerate(FULL)}
def chunks_kv_F(cF, S, ks):
    out = []
    for li in FULL:
        idx = torch.cat([torch.arange(*S['spans'][k], device=DEV) for k in ks]); out.append((cF.layers[li].keys[:, :, idx], cF.layers[li].values[:, :, idx]))
    return out
def chunks_kv_A(G, ks): return [(torch.cat([G[k][j][0] for k in ks], 2), torch.cat([G[k][j][1] for k in ks], 2)) for j in range(len(FULL))]
def kid_chunks(S, ks): return torch.cat([torch.full((S['spans'][k][1] - S['spans'][k][0],), k, dtype=torch.long, device=DEV) for k in ks])
def tokmask(S, ks, part):   # part 'vis' = visual tokens only, 'txt' = all other tokens of the chunks (time text, vision start/end)
    m = torch.cat([S['ids'][S['spans'][k][0]:S['spans'][k][1]] == VTOK for k in ks]); return m if part == 'vis' else ~m
def sub_kv(kv, m): return [(K[:, :, m.to(K.device)], V[:, :, m.to(V.device)]) for K, V in kv]
def donor_caps(cF, mp, targets):
    st = {i: (r.cpu(), cv.cpu()) for i, (r, cv) in lin_states(cF).items()}
    for i in targets:
        f = f'{DON}/{i}.pt'
        if os.path.exists(f): continue
        x = QALL[i]; sid = suffix(x, post_q); r = apass(cF, mp, sid, cap=True)
        torch.save(dict(attn={k: r['cap'][k].cpu() for k in ATT}, state=st, lg=r['lg'], donor_video=x['video_rel']), f + '.tmp'); os.replace(f + '.tmp', f)
        del r
    torch.cuda.empty_cache()
def donor_only(vd, targets):
    t0 = time.time(); Bc = cpu_full(vd); S = gpuS(Bc); del Bc
    VCc = {}
    for k in range(len(S['spans'])): VCc[k] = vis(S, k).cpu(); S['VC'].pop(k)
    cF = prefill_F(S, VCc); del VCc; mp = maxpos(S, len(S['spans']) - 1)
    donor_caps(cF, mp, targets); del cF, S; torch.cuda.empty_cache(); print('donor-only', vd, 'for', len(targets), 'q, s', round(time.time() - t0, 1), flush=True)
def one_video(v, Bc, targets_next):
    qs = [i for i in qof(v) if i not in DONE]
    t0 = time.time(); S = gpuS(Bc); nC = len(S['spans']); mp = maxpos(S, nC - 1)
    plan = {}
    for i in qs:
        x = QALL[i]; evk = evchunks(x, nC); plan[i] = (evk, randspans(x, evk, nC))
    grab = set(k for evk, rs in plan.values() for k in evk + rs[0] + rs[1])
    seed = 0 * 100003 + int(SIDX[v])
    cA, meta, G, VCc = stream_A(S, grab, seed); tA = time.time() - t0
    cF = prefill_F(S, VCc); del VCc; tF = time.time() - t0 - tA
    if args.smoke: print('MEM after both caches GB %.1f (peak %.1f); A entries %d; F tokens %d; grabbed chunks %d' % (torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9, len(meta['chk']), cF.layers[FULL[0]].keys.shape[2], len(G)), flush=True)
    kidA = torch.where(meta['chk'] < 0, torch.full_like(meta['chk'], nC), meta['chk']); kidF = kid_of(S); kvA = kv_of(cA)
    tokA = meta['tok']; kvSel = {li: (cF.layers[li].keys[:, :, tokA], cF.layers[li].values[:, :, tokA]) for li in FULL}
    stF = lin_states(cF)
    for i in qs:
        t1 = time.time(); x = QALL[i]; assert len(x['options']) == 4; sid = suffix(x, post_q); evk, rs = plan[i]
        sets = dict(ev=evk, r0=rs[0], r1=rs[1], prefix=[nC], suffix=[nC + 1])
        ATTd = lambda kid: dict(kid=kid, nseg=nC + 1)
        rA = apass(cA, mp, sid, cap=True, lens=True, att=dict(kid=kidA, nseg=nC + 1, check=bool(args.smoke)))
        rF = apass(cF, mp, sid, cap=True, lens=True, att=ATTd(kidF)); rQ = apass(cq, mpq, sid, lens=True)
        conds = {}
        def run(name, cache, kv=None, kid=None, **kw):
            f = lambda: apass(cache, mp, sid, lens=kid is not None, att=ATTd(kid) if kid is not None else None, **kw)
            r = with_kv(cache, kv, f) if kv is not None else f()
            d = dict(lg=R4(r['lg']))
            if kid is not None: d['lens'] = R4(r['lens'][[15, 19, 23]]); d['mass'] = masses(r['att'], sets)
            conds[name] = d
        for li in FULL: run(f'F>A attn {li}', cA, patch=P_(rF, [('attn', li)]))
        run('F>A attn all', cA, patch=P_(rF, ATT))
        for gn, gl in AGR.items(): run(f'F>A attn {gn}', cA, patch=P_(rF, [('attn', li) for li in gl]))
        run('F>A state all', cA, state=rF['state'])
        for gi, gr in enumerate(LG): run(f'F>A state g{gi}', cA, state={j: rF['state'][j] for j in gr})
        run('F>A attn+state', cA, patch=P_(rF, ATT), state=rF['state'])
        run('F>A lin all', cA, patch=P_(rF, LINK))
        run('F>A all components', cA, patch=P_(rF, ATT + LINK + MLPK)); run('A again', cA)
        dn = torch.load(f'{DON}/{i}.pt') if os.path.exists(f'{DON}/{i}.pt') else None
        if dn is not None:
            run('O>A attn all', cA, patch={k: t.to(DEV) for k, t in dn['attn'].items()})
            run('O>A state all', cA, state={j: (r.to(DEV), cv.to(DEV)) for j, (r, cv) in dn['state'].items()})
        run('A>F attn all', cF, patch=P_(rA, ATT)); run('A>F state all', cF, state=rA['state'])
        run('Asel Fcontent', cA, kv=kvSel, kid=kidA); run('Asel Fcontent Fstate', cA, kv=kvSel, kid=kidA, state=stF)
        for nm, ks in (('ev', evk), ('rand0', rs[0]), ('rand1', rs[1])):
            kk = torch.cat([kidA, kid_chunks(S, ks)])
            run(f'add F {nm}', cA, kv=catkv(kvA, chunks_kv_F(cF, S, ks)), kid=kk)
            run(f'add A {nm}', cA, kv=catkv(kvA, chunks_kv_A(G, ks)), kid=kk)
            for part in ('vis', 'txt'):
                m = tokmask(S, ks, part); kp = torch.cat([kidA, kid_chunks(S, ks)[m]])
                run(f'add F {nm} {part}', cA, kv=catkv(kvA, sub_kv(chunks_kv_F(cF, S, ks), m)), kid=kp)
                if nm == 'ev' and part == 'vis': run(f'add A {nm} {part}', cA, kv=catkv(kvA, sub_kv(chunks_kv_A(G, ks), m)), kid=kp)
        evset = torch.tensor(evk, device=DEV); inA = torch.isin(meta['chk'], evset)
        row = dict(id=i, video=v, donor=DONOR.get(v), donor_ok=dn is not None, grp=QS[i]['grp'], task=QS[i]['task'], match=QS[i].get('match'), boost=QS[i].get('boost'),
                   gt=x['gt'], nC=nC, evk=[evk[0], evk[-1]], rs=[[r[0], r[-1]] for r in rs], nsuffix=len(sid),
                   ev_tok_F=int(sum(S['spans'][k][1] - S['spans'][k][0] for k in evk)), ev_entries_A=int(inA.sum()), ev_members_A=int(meta['cnt'][inA].sum()),
                   ev_recent_A=int((inA & (meta['kind'] == 2)).sum()), nA=len(meta['chk']),
                   lgA=R4(rA['lg']), lgF=R4(rF['lg']), lgQ=R4(rQ['lg']), lensA=R4(rA['lens']), lensF=R4(rF['lens']), lensQ=R4(rQ['lens']),
                   massA=masses(rA['att'], sets), massF=masses(rF['att'], sets), conds=conds, sec_stream=round(tA, 1), sec_prefill=round(tF, 1))
        np.savez_compressed(f'{NPZ}/{i}.npz', attA=rA['att']['mean'].half().numpy(), attF=rF['att']['mean'].half().numpy(),
                            chkA=meta['chk'].cpu().numpy(), cntA=meta['cnt'].cpu().numpy(), resA=rA['res_last'].half().numpy(), resF=rF['res_last'].half().numpy())
        row['sec_q'] = round(time.time() - t1, 1); fo.write(json.dumps(row) + '\n'); fo.flush()
        print('  q', i, QS[i]['grp'], 'A', int(rA['lg'].argmax()) == x['gt'], 'F', int(rF['lg'].argmax()) == x['gt'], 'sec', row['sec_q'], flush=True)
        del rA, rF, rQ; torch.cuda.empty_cache()
    if targets_next: donor_caps(cF, mp, targets_next)
    print(v, 'chunks', nC, 'stream s', round(tA, 1), 'prefill s', round(tF, 1), 'total s', round(time.time() - t0, 1), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    del cA, cF, S, G, kvSel, kvA, stF; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, 'donors', DONOR, flush=True)
from concurrent.futures import ThreadPoolExecutor
if args.smoke:
    v = vids[0]; QS = {i: QS[i] for i in qof(v)[:args.smoke]}
    if any(not os.path.exists(f'{DON}/{i}.pt') for i in QS): donor_only(DONOR[v], list(QS))
    one_video(v, cpu_full(v), [])
else:
    v0 = vids[0]; miss0 = [i for i in qof(v0) if i not in DONE and not os.path.exists(f'{DON}/{i}.pt')]
    if miss0 and len(vids) > 1 and DONOR[v0] == vids[-1]: donor_only(vids[-1], miss0)
    elif miss0: donor_only(DONOR[v0], miss0)
    EX = ThreadPoolExecutor(1); todo = []
    for j, v in enumerate(vids):
        nxt = vids[j + 1] if j + 1 < len(vids) else None
        tn = [i for i in qof(nxt) if not os.path.exists(f'{DON}/{i}.pt')] if nxt else []
        own = [i for i in qof(v) if i not in DONE]
        if own or tn: todo.append((v, tn))
    fut = {todo[0][0]: EX.submit(cpu_full, todo[0][0])} if todo else {}
    for j, (v, tn) in enumerate(todo):
        Bc = fut.pop(v).result()
        if j + 1 < len(todo): fut[todo[j + 1][0]] = EX.submit(cpu_full, todo[j + 1][0])
        miss = [i for i in qof(v) if i not in DONE and not os.path.exists(f'{DON}/{i}.pt')]
        if miss: donor_only(DONOR[v], miss)
        if not [i for i in qof(v) if i not in DONE]:   # only donor captures needed
            S = gpuS(Bc); VCc = {}
            for k in range(len(S['spans'])): VCc[k] = vis(S, k).cpu(); S['VC'].pop(k)
            cF = prefill_F(S, VCc); donor_caps(cF, maxpos(S, len(S['spans']) - 1), tn); del cF, S, VCc; torch.cuda.empty_cache()
        else: one_video(v, Bc, tn)
        del Bc
print('ALL_DONE', flush=True)
