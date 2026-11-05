"""ovo-61 (2026-11-04) matched replacement for questions the full KV gets wrong but the evidence clip gets right (follows ovo-60).
Per question, in one job: clip runs (own evidence clip [a-5, b+5] s; random non-evidence clip of the same video, same chunk count and
per-chunk token counts; another video's frames at the clip's slots) and the full-KV run of the video up to the question time.
In the full-KV answer pass, in chosen full-attention layers:
  kv   : keys / values of the clip-window tokens (all chunks of [a-5, b+5]) replaced by the source run's keys / values of its clip tokens;
         keys taken before rotary encoding (k_norm output captured during the source prefill) and rotated at the full-KV positions;
  q    : queries of the whole answer suffix replaced (as ovo-60, q_norm output, rotated at the full-KV positions);
  qkv  : both, from the same source run.
Sources: own, rand, other. Layer sets 15/19/23 and all 8. DeltaNet states untouched. Identity check: the full run's own keys
(captured during its prefill) + own values + own queries put back must reproduce the plain pass exactly."""
import os, sys, json, time, math, argparse, random
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--smoke_video', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--maxsec', type=float, default=4320); ap.add_argument('--selfmax', type=int, default=30000)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m39lib import *
import torch, numpy as np
assert abs(CS - 1) < 1e-6
OUT = os.path.abspath(args.out); OD = os.path.dirname(OUT); NPZ = f'{OD}/npz'; os.makedirs(NPZ, exist_ok=True)
SEL = json.load(open(args.qsel)); QS = {int(k): v for k, v in SEL['q'].items()}; VALL = SEL['videos']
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
def clipks(x, nC):   # as mech40 / dose44 / mq60
    a, b = float(x['ev_a']), float(x['ev_b']); lo = max(0, int(math.floor((a - 5) / CS))); hi = min(nC, int(math.ceil((b + 5) / CS)))
    mn = int(math.ceil(4 / CS))
    if hi - lo < mn: hi = min(nC, lo + mn); lo = max(0, hi - mn)
    e0 = int(math.floor(a / CS)); evk = [k for k in range(e0, max(e0 + 1, int(math.ceil(b / CS)))) if 0 <= k < nC]
    if not evk: evk = [min(nC - 1, max(0, e0))]
    return list(range(lo, hi)), evk
def rot(x): y = dict(x); y['options'] = x['options'][1:] + x['options'][:1]; return y
# ---------------- hooks: q_norm output = pre-rotary query (.., Hq, d); k_norm output = pre-rotary key (.., Hk, d)
QN = dict(cap=None, src=None, mask=None, nfire={})
KC = dict(on=False, off={}, lo=0, hi=0, buf={})
def _hq(li):
    def h(mod, inp, out):
        if QN['cap'] is not None: QN['cap'][li] = out.detach().reshape(-1, *out.shape[-2:]).clone()
        s = QN['src']
        if s is not None and li in s:
            o = out.clone(); vv = o.view(-1, *o.shape[-2:]); m = QN['mask']; assert vv.shape == s[li].shape, (li, vv.shape, s[li].shape)
            vv[m] = s[li][m].to(vv.dtype); QN['nfire'][li] = QN['nfire'].get(li, 0) + 1; return o
        return None
    return h
def _hk(li):
    def h(mod, inp, out):
        if not KC['on']: return None
        o = out.detach().reshape(-1, *out.shape[-2:]); n = o.shape[0]; a = KC['off'].get(li, 0); KC['off'][li] = a + n
        lo, hi = max(KC['lo'], a), min(KC['hi'], a + n)
        if lo < hi: KC['buf'].setdefault(li, []).append((lo, o[lo - a:hi - a].clone()))
        return None
    return h
for _li in FULL:
    lm.layers[_li].self_attn.q_norm.register_forward_hook(_hq(_li)); lm.layers[_li].self_attn.k_norm.register_forward_hook(_hk(_li))
def prefill_cap(S, lo, hi):
    """block prefill with capture of pre-rotary keys for absolute token rows [lo, hi) in every full-attention layer -> {li: (hi-lo, Hk, d)}"""
    KC.update(on=hi > lo, off={}, lo=lo, hi=hi, buf={})
    try: cache, mp = prefill(S, args.block)
    finally: KC['on'] = False
    K = {}
    if hi > lo:
        for li in FULL:
            parts = sorted(KC['buf'][li], key=lambda t: t[0]); assert parts[0][0] == lo; K[li] = torch.cat([p for _, p in parts], 0); assert K[li].shape[0] == hi - lo
    KC['buf'] = {}
    return cache, mp, K
def rope_k(kpre, pos):   # kpre (N, Hk, d) bf16, pos (3, 1, N) -> (1, Hk, N, d) rotated as in the model forward
    k = kpre.transpose(0, 1)[None]; cos, sin = lm.rotary_emb(k, pos); _, kr = apply_rotary_pos_emb(k, k, cos, sin); return kr
def run(cache, mp, sid, att=None, capture=False, src=None, mask=None, kv=None):
    """kv: dict(a=, b=, layers={li: (K_rot (1,Hk,n,d), V (1,Hk,n,d))}) written in place into cache rows [a, b) and restored afterwards."""
    old = {}
    if kv is not None:
        a, b = kv['a'], kv['b']
        for li, (Kn, Vn) in kv['layers'].items():
            Lr = cache.layers[li]; assert Kn.shape == Lr.keys[:, :, a:b].shape, (li, Kn.shape, Lr.keys[:, :, a:b].shape)
            old[li] = (Lr.keys[:, :, a:b].clone(), Lr.values[:, :, a:b].clone()); Lr.keys[:, :, a:b] = Kn; Lr.values[:, :, a:b] = Vn
    QN.update(cap={} if capture else None, src=src, mask=mask)
    try: r = apass(cache, mp, sid, att=att)
    finally:
        c_ = QN['cap']; QN.update(cap=None, src=None, mask=None)
        for li, (Ko, Vo) in old.items(): cache.layers[li].keys[:, :, kv['a']:kv['b']] = Ko; cache.layers[li].values[:, :, kv['a']:kv['b']] = Vo
    if capture: r['q'] = c_
    return r
def kid3(S, evk_idx):   # 0 prefix, 1 non-evidence video chunk, 2 evidence chunk (indices into S['ks'])
    N = S['spans'][-1][1]; kid = torch.ones(N, dtype=torch.long, device=DEV); kid[:S['spans'][0][0]] = 0
    for j in evk_idx: a, b = S['spans'][j]; kid[a:b] = 2
    return kid
LSETS = {'L15_19_23': [15, 19, 23], 'all8': list(FULL)}
pre_q, post_q = qprefix()
def cpu_full(v):
    V = Vid(v, all_frames=True); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return V, Bc
def ndig(k): return len(str(int(k)))
def randclip(i, ks, x, nC):
    """same chunk count, no overlap with the evidence +-30 s (fallback: with the clip), same timestamp digit count chunk by chunk."""
    n = len(ks); a, b = float(x['ev_a']), float(x['ev_b']); rg = random.Random(f'ovo61:{i}'); dg = [ndig(k) for k in ks]
    ok = lambda s: all(ndig(s + j) == dg[j] for j in range(n))
    far = [s for s in range(0, nC - n + 1) if (s + n <= a - 30 or s >= b + 30) and ok(s)]
    if not far: far = [s for s in range(0, nC - n + 1) if (s + n <= ks[0] or s > ks[-1]) and ok(s)]
    if not far: return None
    s = rg.choice(far); return list(range(s, s + n))
def one_video(vi, v, fut):
    qs = [i for i in QS if QALL[i]['video_rel'] == v and i not in DONE and QALL[i]['ev_a'] is not None]
    t0 = time.time(); V, Bc = fut.pop(v).result()
    if vi + 1 < len(vids): fut[vids[vi + 1]] = EX.submit(cpu_full, vids[vi + 1])
    nC = V.nC; i0 = VALL.index(v); cand = [VALL[(i0 + j) % len(VALL)] for j in range(1, len(VALL))]
    S = build_gpu(Bc); S['ks'] = Bc['ks']; del Bc; assert S['post'] == post_q; tdec = time.time() - t0
    if args.smoke: qs = sorted(qs, key=lambda i: (QS[i]['grp'] != 'D1', i))[:args.smoke]
    CL = {i: clipks(QALL[i], nC) for i in qs}; sp = S['spans']
    # identity check rows: the clip window of the first question whose window is small enough
    chk = next((i for i in qs if sp[CL[i][0][-1]][1] - sp[CL[i][0][0]][0] <= args.selfmax), None)
    lo, hi = (sp[CL[chk][0][0]][0], sp[CL[chk][0][-1]][1]) if chk is not None else (0, 0)
    cache, mp, KF = prefill_cap(S, lo, hi); tpre = time.time() - t0 - tdec
    if args.smoke: print('MEM after prefill GB %.1f (peak %.1f), tokens %d' % (torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9, sp[-1][1]), flush=True)
    for qi, i in enumerate(qs):
        t1 = time.time(); x = QALL[i]; sid = suffix(x, S['post']); ks, evk = CL[i]; M = torch.ones(len(sid), dtype=torch.bool, device=DEV)
        a, b = sp[ks[0]][0], sp[ks[-1]][1]; posF = S['pos'][:, :, a:b]; lensF = [sp[k][1] - sp[k][0] for k in ks]; idsF = S['ids'][a:b]
        kidF = kid3(S, evk); att = dict(kid=kidF, nseg=3)
        rN = run(cache, mp, sid, att=att, capture=True); qF = rN['q']
        cond = {'none': dict(lg=R4(rN['lg']), am=rN['att']['mean'].half().numpy(), al=rN['att']['last'].half().numpy())}
        rR = apass(cache, mp, suffix(rot(x), S['post'])); cond['none_rot'] = dict(lg=R4(np.roll(rR['lg'].numpy(), 1)))
        def go(name, layers, q=None, kvs=None, withatt=True):
            QN['nfire'] = {}
            kv = None if kvs is None else dict(a=a, b=b, layers={li: kvs[li] for li in layers})
            r = run(cache, mp, sid, att=att if withatt else None, src=None if q is None else {li: q[li] for li in layers}, mask=M, kv=kv)
            if q is not None: assert set(QN['nfire']) == set(layers), (name, QN['nfire'])
            d = dict(lg=R4(r['lg']))
            if withatt: d['am'] = r['att']['mean'].half().numpy(); d['al'] = r['att']['last'].half().numpy()
            cond[name] = d
        if i == chk:   # identity: own pre-rotary keys re-rotated at their positions + own values + own queries
            kvself = {li: (rope_k(KF[li], posF), cache.layers[li].values[:, :, a:b].clone()) for li in FULL}
            go('self_qkv_all8', LSETS['all8'], q=qF, kvs=kvself, withatt=False); go('self_kv_all8', LSETS['all8'], kvs=kvself, withatt=False)
            kdiff = max(float((kvself[li][0] - cache.layers[li].keys[:, :, a:b]).abs().max()) for li in FULL)
            print('CHECK', i, 'self qkv equal none', cond['self_qkv_all8']['lg'] == cond['none']['lg'], 'self kv equal none', cond['self_kv_all8']['lg'] == cond['none']['lg'],
                  'max |re-rotated key - cache key|', kdiff, flush=True); del kvself
        donor = next(u for u in cand if VNC[u] > max(ks)); rks = randclip(i, ks, x, nC); info = dict(dropped={})
        for nm in ('own', 'rand', 'other'):
            if nm == 'rand' and rks is None: info['dropped'][nm] = 'no window'; continue
            kk = rks if nm == 'rand' else ks
            if nm == 'other': Dv = Vid(donor, wh=(V.W, V.H)); fr = Dv.frames([k % Dv.nC for k in kk])
            else: fr = V.frames(kk)
            Sc = build(fr, kk, nC); spc = Sc['spans']; ac, bc = spc[0][0], spc[-1][1]; lensC = [e - s for s, e in spc]
            if lensC != lensF:
                info['dropped'][nm] = f'chunk token counts differ: {sum(u != w for u, w in zip(lensC, lensF))} chunks'; del Sc; continue
            idsC = Sc['ids'][ac:bc]; nd = int((idsC != idsF).sum()); vm = bool(((idsC == VTOK) == (idsF == VTOK)).all())
            info[f'ids_diff_{nm}'] = nd
            if not vm: info['dropped'][nm] = 'visual token layout differs'; del Sc; continue
            cc, mpc, KC_ = prefill_cap(Sc, ac, bc)
            ev_idx = [j for j, k in enumerate(kk) if k in set(evk)] if nm != 'rand' else []
            r = run(cc, mpc, sid, att=dict(kid=kid3(Sc, ev_idx), nseg=3), capture=True)
            if qi == 0 and nm == 'own':   # the captured clip keys rotated at the clip's own positions must equal the clip cache keys
                print('CHECK own clip key rebuild max diff', max(float((rope_k(KC_[li], Sc['pos'][:, :, ac:bc]) - cc.layers[li].keys[:, :, ac:bc]).abs().max()) for li in FULL),
                      'ids differing', nd, repr(proc.tokenizer.decode(idsC[:3].tolist())), 'vs', repr(proc.tokenizer.decode(idsF[:3].tolist())), flush=True)
            info[f'base_{nm}'] = dict(lg=R4(r['lg'])); bam = r['att']['mean'].half().numpy()
            qS = r['q']; kvS = {li: (rope_k(KC_[li], posF), cc.layers[li].values[:, :, ac:bc].clone()) for li in FULL}
            del cc, KC_, r; torch.cuda.empty_cache()
            for ln, layers in LSETS.items():
                go(f'qkv_{nm}_{ln}', layers, q=qS, kvs=kvS)
                if nm == 'own': go(f'kv_own_{ln}', layers, kvs=kvS); go(f'q_own_{ln}', layers, q=qS)
            info[f'bam_{nm}'] = bam; del qS, kvS, Sc; torch.cuda.empty_cache()
        names = [n for n in cond if 'am' in cond[n]]; bn = [n for n in ('own', 'rand', 'other') if f'bam_{n}' in info]
        np.savez_compressed(f'{NPZ}/{i}.npz', cond=np.array(names), am=np.stack([cond[n].pop('am') for n in names]), al=np.stack([cond[n].pop('al') for n in names]),
                            base=np.array(bn), bam=np.stack([info.pop(f'bam_{n}') for n in bn]) if bn else np.zeros(0))
        row = dict(id=i, video=v, grp=QS[i]['grp'], match=QS[i].get('match'), task=x['task'], gt=x['gt'], nC=nC, ks=[ks[0], ks[-1]], evk=[evk[0], evk[-1]],
                   rks=[rks[0], rks[-1]] if rks else None, donor=donor, L=len(sid), ntok_window=int(b - a),
                   base={n: info[f'base_{n}']['lg'] for n in bn}, dropped=info['dropped'], ids_diff={n: info.get(f'ids_diff_{n}') for n in ('own', 'rand', 'other')},
                   cond={n: cond[n]['lg'] for n in cond}, sec_prefill_video=round(tpre, 1), sec_q=round(time.time() - t1, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush(); del rN, rR, qF; torch.cuda.empty_cache()
        if args.smoke: print('q', i, 'sec', row['sec_q'], 'dropped', info['dropped'], 'GB peak', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    print(vi + 1, '/', len(vids), v, 'chunks', nC, 'prefill s', round(tpre, 1), 'total s', round(time.time() - t0, 1), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    del cache, S, KF; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
vids = [v for v in vids if any(QALL[i]['video_rel'] == v and i not in DONE and QALL[i]['ev_a'] is not None for i in QS)]
print('part', args.part, 'videos', len(vids), vids, flush=True)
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
