"""ovo-63 (2026-11-04) layer-by-layer localisation for questions the full KV gets wrong and the evidence clip gets right (after ovo-61).
Full-KV run of the video; per question the clip window = chunks of [a-5, b+5] s. In the full-KV run the residual stream (layer input)
of the clip-window tokens AND the answer-suffix tokens at layer L is replaced by the residual of the same tokens in a source clip run
(own evidence clip / random same-length clip of the same video / another video's frames at the clip slots); the window tokens are then
re-run through all layers inside the full context (keys before the window from the full KV, DeltaNet state at the window start
snapshotted during prefill, same block boundaries as the prefill), their new keys / values are written into the cache, and the suffix
is answered. Tokens after the window keep their cached keys / values; the DeltaNet state at the question time is the full-KV one.
Component conditions (own source only), cumulative over all layers below L: attn = outputs of the full-attention modules replaced,
lin = outputs of the DeltaNet modules replaced (window + suffix tokens), everything else recomputed.
Identity check: re-running the window without replacement must give the cached keys / values and the plain answer bit for bit."""
import os, sys, json, time, math, argparse, random, csv
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--roles', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--smoke_video', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--maxsec', type=float, default=4320); ap.add_argument('--maxwin', type=int, default=15000)
ap.add_argument('--res_own', default='4,8,12,16,20,24,28'); ap.add_argument('--res_ctl', default='8,16,24'); ap.add_argument('--comp', default='8,16,24,32')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m39lib import *
import torch, numpy as np
assert abs(CS - 1) < 1e-6
OUT = os.path.abspath(args.out); OD = os.path.dirname(OUT); NPZ = f'{OD}/npz'; os.makedirs(NPZ, exist_ok=True)
SEL = json.load(open(args.qsel)); VALL = SEL['videos']
ROLE = {int(r['id']): r['role'] for r in csv.DictReader(open(args.roles))}
QS = {int(k): v for k, v in SEL['q'].items() if ROLE.get(int(k)) in ('wrong_full_right_clip', 'right_both')}
RES_OWN = [int(u) for u in args.res_own.split(',')]; RES_CTL = [int(u) for u in args.res_ctl.split(',')]; COMP = [int(u) for u in args.comp.split(',')]
VLEN = {v: max([float(QALL[i]['realtime']) for i in QS if QALL[i]['video_rel'] == v], default=0) for v in VALL}
VNC = {v: max(nvis(x['realtime']) for x in QALL.values() if x['video_rel'] == v) for v in VALL}
USE = [v for v in VALL if 0 < VLEN[v] <= args.maxsec]
need = {v: max(nvis(QALL[i]['realtime']) for i in QS if QALL[i]['video_rel'] == v) for v in USE}
order = sorted(USE, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
vids = assign[args.part] if not args.smoke else [args.smoke_video or sorted(USE, key=lambda v: need[v])[0]]
DONE = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: DONE.add(json.loads(l)['id'])
        except Exception: pass
fo = open(OUT, 'a')
def R4(t): return [round(float(u), 4) for u in t]
def clipks(x, nC):
    a, b = float(x['ev_a']), float(x['ev_b']); lo = max(0, int(math.floor((a - 5) / CS))); hi = min(nC, int(math.ceil((b + 5) / CS)))
    mn = int(math.ceil(4 / CS))
    if hi - lo < mn: hi = min(nC, lo + mn); lo = max(0, hi - mn)
    e0 = int(math.floor(a / CS)); evk = [k for k in range(e0, max(e0 + 1, int(math.ceil(b / CS)))) if 0 <= k < nC]
    if not evk: evk = [min(nC - 1, max(0, e0))]
    return list(range(lo, hi)), evk
def rot(x): y = dict(x); y['options'] = x['options'][1:] + x['options'][:1]; return y
def ndig(k): return len(str(int(k)))
def randclip(i, ks, x, nC):   # identical to ovo-61 (same seed), so the same random windows are used
    n = len(ks); a, b = float(x['ev_a']), float(x['ev_b']); rg = random.Random(f'ovo61:{i}'); dg = [ndig(k) for k in ks]
    ok = lambda s: all(ndig(s + j) == dg[j] for j in range(n))
    far = [s for s in range(0, nC - n + 1) if (s + n <= a - 30 or s >= b + 30) and ok(s)]
    if not far: far = [s for s in range(0, nC - n + 1) if (s + n <= ks[0] or s > ks[-1]) and ok(s)]
    if not far: return None
    s = rg.choice(far); return list(range(s, s + n))
def kid3(S, evk_idx):
    N = S['spans'][-1][1]; kid = torch.ones(N, dtype=torch.long, device=DEV); kid[:S['spans'][0][0]] = 0
    for j in evk_idx: a, b = S['spans'][j]; kid[a:b] = 2
    return kid
# ---------------- hooks on block / attention / DeltaNet outputs: capture (to CPU) or replace whole call rows
H = dict(cap=None, keys=set(), patch=None, nfire={})
def _mk(key):
    def h(mod, inp, out):
        tup = isinstance(out, tuple); o = out[0] if tup else out
        if H['cap'] is not None and key in H['keys']: H['cap'].setdefault(key, []).append(o[0].detach().to('cpu', copy=True))
        p = H['patch']
        if p is not None and key in p:
            o = o.clone(); assert tuple(p[key].shape) == tuple(o.shape[1:]), (key, p[key].shape, o.shape); o[0] = p[key]
            H['nfire'][key] = H['nfire'].get(key, 0) + 1
            return (o,) + tuple(out[1:]) if tup else o
        return None
    return h
for _i, _l in enumerate(lm.layers):
    _l.register_forward_hook(_mk(('block', _i)))
    if _i in FULL: _l.self_attn.register_forward_hook(_mk(('attn', _i)))
    else: _l.linear_attn.register_forward_hook(_mk(('lin', _i)))
def keyset(kind, L):
    if kind == 'res': return [('block', L - 1)]
    if kind == 'attn': return [('attn', li) for li in FULL if li < L]
    return [('lin', li) for li in LIN if li < L]
CONDS_OWN = [('res', L) for L in RES_OWN] + [('attn', L) for L in COMP] + [('lin', L) for L in COMP]
CONDS_CTL = [('res', L) for L in RES_CTL]
CAPK_OWN = sorted({k for kind, L in CONDS_OWN for k in keyset(kind, L)}); CAPK_CTL = sorted({k for kind, L in CONDS_CTL for k in keyset(kind, L)})
pre_q, post_q = qprefix()
def cpu_full(v):
    V = Vid(v, all_frames=True); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return V, Bc
@torch.no_grad()
def prefill_b(S, bounds, snaps):
    """block prefill with block boundaries `bounds` (chunk indices incl. 0 and n); DeltaNet states snapshotted at chunk indices `snaps`."""
    P = S['P']; cache = fwd(S, 0, P, None); sp = S['spans']; SN = {}
    for c0, c1 in zip(bounds[:-1], bounds[1:]):
        if c0 in snaps: SN[c0] = lin_states(cache)
        ks = list(range(c0, c1)); visb(S, ks); cache = fwd(S, sp[c0][0], sp[c1 - 1][1], cache, ks)
        for k in ks: S['VC'].pop(k, None)
    assert cache.layers[FULL[0]].keys.shape[2] == sp[-1][1]
    return cache, maxpos(S, len(sp) - 1), SN
@torch.no_grad()
def clip_capture(Sc, sid, keys):
    """clip run (prefix + clip chunks): captures outputs `keys` for all chunk tokens and for the suffix; returns lg, att, window dict, suffix dict."""
    P = Sc['P']; cache = fwd(Sc, 0, P, None); sp = Sc['spans']; n = len(sp); H.update(cap={}, keys=set(keys))
    try:
        for j0 in range(0, n, args.block):
            ks = list(range(j0, min(n, j0 + args.block))); visb(Sc, ks); cache = fwd(Sc, sp[ks[0]][0], sp[ks[-1]][1], cache, ks)
            for k in ks: Sc['VC'].pop(k, None)
        W = {k: torch.cat(v, 0) for k, v in H['cap'].items()}; H['cap'] = {}
        r = apass(cache, maxpos(Sc, n - 1), sid, att=dict(kid=kid3(Sc, Sc['evidx']), nseg=3))
        U = {k: v[0] for k, v in H['cap'].items()}
    finally: H.update(cap=None, keys=set())
    del cache; return r, W, U
@torch.no_grad()
def window_rerun(S, cache, a, b, wb, snap, W, keys):
    """re-run window token rows [a, b) (sub-blocks wb, chunk index pairs) in the full context, replacing outputs `keys` with W rows.
    returns {li: (K, V)} cloned window keys / values for every full-attention layer; cache restored."""
    orig = kv_of(cache); st = lin_states(cache); sp = S['spans']
    save = {li: (orig[li][0][:, :, a:b].clone(), orig[li][1][:, :, a:b].clone()) for li in FULL}
    def _wrap(li):   # write new keys / values in place into the full-length tensors (flat memory); expose the prefix [0, ptr) as a view
        Lr = cache.layers[li]; Kf, Vf = orig[li]; ptr = [a]
        def upd(key_states, value_states, *x, **kw):
            n = key_states.shape[2]; s0 = ptr[0]; Kf[:, :, s0:s0 + n] = key_states; Vf[:, :, s0:s0 + n] = value_states; ptr[0] = s0 + n
            Lr.keys = Kf[:, :, :s0 + n]; Lr.values = Vf[:, :, :s0 + n]; return Lr.keys, Lr.values
        Lr.update = upd; Lr.keys = Kf[:, :, :a]; Lr.values = Vf[:, :, :a]
    try:
        for li in FULL: _wrap(li)
        set_lin(cache, snap)
        for c0, c1 in wb:
            sa, sb = sp[c0][0], sp[c1 - 1][1]; ks = list(range(c0, c1))
            H['patch'] = {k: W[k][sa - a:sb - a].to(DEV) for k in keys} if keys else None
            visb(S, ks); fwd(S, sa, sb, cache, ks)
        new = {li: (orig[li][0][:, :, a:b].clone(), orig[li][1][:, :, a:b].clone()) for li in FULL}
    finally:
        H['patch'] = None
        for li in FULL:
            Lr = cache.layers[li]
            if 'update' in Lr.__dict__: del Lr.__dict__['update']
            orig[li][0][:, :, a:b] = save[li][0]; orig[li][1][:, :, a:b] = save[li][1]
        set_kv(cache, orig); set_lin(cache, st)
    return new
@torch.no_grad()
def answer(cache, mp, sid, a, b, new, U, keys, att):
    old = {}
    if new is not None:
        for li in FULL: Lr = cache.layers[li]; old[li] = (Lr.keys[:, :, a:b].clone(), Lr.values[:, :, a:b].clone()); Lr.keys[:, :, a:b] = new[li][0]; Lr.values[:, :, a:b] = new[li][1]
    H['patch'] = {k: U[k].to(DEV) for k in keys} if keys else None
    try: r = apass(cache, mp, sid, att=att)
    finally:
        H['patch'] = None
        for li, (Ko, Vo) in old.items(): cache.layers[li].keys[:, :, a:b] = Ko; cache.layers[li].values[:, :, a:b] = Vo
    return r
def one_video(vi, v, fut):
    qs = [i for i in QS if QALL[i]['video_rel'] == v and i not in DONE and QALL[i]['ev_a'] is not None]
    t0 = time.time(); V, Bc = fut.pop(v).result()
    if vi + 1 < len(vids): fut[vids[vi + 1]] = EX.submit(cpu_full, vids[vi + 1])
    nC = V.nC; i0 = VALL.index(v); cand = [VALL[(i0 + j) % len(VALL)] for j in range(1, len(VALL))]
    S = build_gpu(Bc); S['ks'] = Bc['ks']; del Bc; assert S['post'] == post_q; tdec = time.time() - t0; sp = S['spans']
    CL = {i: clipks(QALL[i], nC) for i in qs}
    skipped = [i for i in qs if sp[CL[i][0][-1]][1] - sp[CL[i][0][0]][0] > args.maxwin]
    for i in skipped: fo.write(json.dumps(dict(id=i, video=v, grp=QS[i]['grp'], role=ROLE[i], skipped='window tokens %d > %d' % (sp[CL[i][0][-1]][1] - sp[CL[i][0][0]][0], args.maxwin))) + '\n'); fo.flush()
    qs = [i for i in qs if i not in skipped]
    if args.smoke: qs = sorted(qs, key=lambda i: (QS[i]['grp'] != 'D1', i))[:args.smoke]
    bounds = sorted(set(range(0, nC, args.block)) | {nC} | {CL[i][0][0] for i in qs} | {CL[i][0][-1] + 1 for i in qs})
    cache, mp, SN = prefill_b(S, bounds, {CL[i][0][0] for i in qs}); tpre = time.time() - t0 - tdec
    if args.smoke: print('MEM after prefill GB %.1f (peak %.1f), tokens %d' % (torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9, sp[-1][1]), flush=True)
    first = True
    for i in qs:
        t1 = time.time(); x = QALL[i]; sid = suffix(x, S['post']); ks, evk = CL[i]
        a, b = sp[ks[0]][0], sp[ks[-1]][1]; wb = [(c0, c1) for c0, c1 in zip(bounds[:-1], bounds[1:]) if c0 >= ks[0] and c1 <= ks[-1] + 1]
        assert wb[0][0] == ks[0] and wb[-1][1] == ks[-1] + 1
        lensF = [sp[k][1] - sp[k][0] for k in ks]; idsF = S['ids'][a:b]; att = dict(kid=kid3(S, evk), nseg=3); snap = SN[ks[0]]
        cond = {}
        def put(name, r, withatt=True):
            d = dict(lg=R4(r['lg']))
            if withatt and 'att' in r: d['am'] = r['att']['mean'].half().numpy(); d['al'] = r['att']['last'].half().numpy()
            cond[name] = d
        put('none', answer(cache, mp, sid, a, b, None, None, [], att))
        put('none_rot', apass(cache, mp, suffix(rot(x), S['post'])), withatt=False)
        if first:   # identity: re-run the window without replacement
            new = window_rerun(S, cache, a, b, wb, snap, None, [])
            kd = max(float((new[li][0] - cache.layers[li].keys[:, :, a:b]).abs().max()) for li in FULL); vd = max(float((new[li][1] - cache.layers[li].values[:, :, a:b]).abs().max()) for li in FULL)
            put('self_rerun', answer(cache, mp, sid, a, b, new, None, [], None), withatt=False); del new
            print('CHECK', i, 'window re-run max |dK|', kd, '|dV|', vd, 'answer equal none', cond['self_rerun']['lg'] == cond['none']['lg'], flush=True); first = False
        donor = next(u for u in cand if VNC[u] > max(ks)); rks = randclip(i, ks, x, nC); info = dict(dropped={}, base={})
        for nm in ('own', 'rand', 'other'):
            if nm == 'rand' and rks is None: info['dropped'][nm] = 'no window'; continue
            kk = rks if nm == 'rand' else ks
            if nm == 'other': Dv = Vid(donor, wh=(V.W, V.H)); fr = Dv.frames([k % Dv.nC for k in kk])
            else: fr = V.frames(kk)
            Sc = build(fr, kk, nC); spc = Sc['spans']; lensC = [e - s for s, e in spc]
            if lensC != lensF: info['dropped'][nm] = 'chunk token counts differ'; del Sc; continue
            idsC = Sc['ids'][spc[0][0]:spc[-1][1]]
            if not bool(((idsC == VTOK) == (idsF == VTOK)).all()): info['dropped'][nm] = 'visual token layout differs'; del Sc; continue
            Sc['evidx'] = [j for j, k in enumerate(kk) if k in set(evk)] if nm != 'rand' else []
            rc, W, U = clip_capture(Sc, sid, CAPK_OWN if nm == 'own' else CAPK_CTL); info['base'][nm] = R4(rc['lg']); del Sc, rc
            for kind, L in (CONDS_OWN if nm == 'own' else CONDS_CTL):
                keys = keyset(kind, L); H['nfire'] = {}
                new = window_rerun(S, cache, a, b, wb, snap, W, keys)
                nw = dict(H['nfire']); H['nfire'] = {}
                r = answer(cache, mp, sid, a, b, new, U, keys, att if nm == 'own' else None); del new
                assert all(H['nfire'].get(k, 0) == 1 and nw.get(k, 0) == len(wb) for k in keys), (kind, L, nw, H['nfire'])
                put(f'{nm}_{kind}{L}', r, withatt=nm == 'own')
            del W, U; torch.cuda.empty_cache()
        names = [n for n in cond if 'am' in cond[n]]
        np.savez_compressed(f'{NPZ}/{i}.npz', cond=np.array(names), am=np.stack([cond[n].pop('am') for n in names]), al=np.stack([cond[n].pop('al') for n in names]))
        row = dict(id=i, video=v, grp=QS[i]['grp'], role=ROLE[i], task=x['task'], gt=x['gt'], nC=nC, ks=[ks[0], ks[-1]], evk=[evk[0], evk[-1]], rks=[rks[0], rks[-1]] if rks else None,
                   donor=donor, ntok_window=int(b - a), nsub=len(wb), base=info['base'], dropped=info['dropped'], cond={n: cond[n]['lg'] for n in cond},
                   sec_prefill_video=round(tpre, 1), sec_q=round(time.time() - t1, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush(); torch.cuda.empty_cache()
        if args.smoke: print('q', i, 'window tok', b - a, 'sec', row['sec_q'], 'dropped', info['dropped'], 'GB peak', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    print(vi + 1, '/', len(vids), v, 'chunks', nC, 'prefill s', round(tpre, 1), 'total s', round(time.time() - t0, 1), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    del cache, S, SN; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
vids = [v for v in vids if any(QALL[i]['video_rel'] == v and i not in DONE and QALL[i]['ev_a'] is not None for i in QS)]
print('part', args.part, 'videos', len(vids), vids, 'questions', sum(QALL[i]['video_rel'] in vids for i in QS), flush=True)
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {vids[0]: EX.submit(cpu_full, vids[0])} if vids else {}
for vi, v in enumerate(vids):
    oom = False
    try: one_video(vi, v, fut)
    except torch.cuda.OutOfMemoryError: oom = True
    if oom:
        import gc; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); print('OOM_SKIP', v, flush=True)
        if vi + 1 < len(vids) and vids[vi + 1] not in fut: fut[vids[vi + 1]] = EX.submit(cpu_full, vids[vi + 1])
print('ALL_DONE', flush=True)
