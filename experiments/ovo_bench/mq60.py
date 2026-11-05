"""ovo-60 (2026-11-04) query replacement for hard case 1 (full KV wrong, evidence clip right), Qwen3.5-9B, mainstream encoding.
Per question, in one job: (i) evidence clip [a-5, b+5] s + question (clip run); (ii) full KV of the video up to the question time + question.
In (ii) the queries of the answer suffix tokens in chosen full-attention layers are replaced by the queries of the same tokens in a source
run; keys / values of the context stay those of the full KV. The replacement is applied on the q_norm output (before rotary position
encoding), so (ii)'s positions are rotated in afterwards. Sources: own clip (i); a random non-evidence clip of the same video, same length,
own timestamps; another video's frames at the clip's slots (same timestamps); (ii) itself (identity check).
Layer sets: 15/19/23, all 8 full-attention layers, 15 only, 23 only. Token scope: whole suffix; question+options only; tail (instruction
and template after the options, includes the last token). Extra: query + gate (q_proj output) in all 8 layers.
Readouts: letter scores; attention mass of the suffix (mean over tokens and last token) on prefix / non-evidence video / evidence / suffix."""
import os, sys, json, time, math, argparse, random
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--smoke_video', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--maxsec', type=float, default=4320)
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
def clipks(x, nC):   # as mech40 / dose44
    a, b = float(x['ev_a']), float(x['ev_b']); lo = max(0, int(math.floor((a - 5) / CS))); hi = min(nC, int(math.ceil((b + 5) / CS)))
    mn = int(math.ceil(4 / CS))
    if hi - lo < mn: hi = min(nC, lo + mn); lo = max(0, hi - mn)
    e0 = int(math.floor(a / CS)); evk = [k for k in range(e0, max(e0 + 1, int(math.ceil(b / CS)))) if 0 <= k < nC]
    if not evk: evk = [min(nC - 1, max(0, e0))]
    return list(range(lo, hi)), evk
def rot(x): y = dict(x); y['options'] = x['options'][1:] + x['options'][:1]; return y
# ---------------- query hooks (q_norm output = pre-rotary query, (.., Hq, d); q_proj output = query + gate before norm)
QN = dict(cap=None, capP=None, src=None, srcP=None, mask=None, nfire={})
def _hq(li):
    def h(mod, inp, out):
        if QN['cap'] is not None: QN['cap'][li] = out.detach().reshape(-1, *out.shape[-2:]).clone()
        s = QN['src']
        if s is not None and li in s:
            o = out.clone(); vv = o.view(-1, *o.shape[-2:]); m = QN['mask']; assert vv.shape == s[li].shape, (li, vv.shape, s[li].shape)
            vv[m] = s[li][m].to(vv.dtype); QN['nfire'][li] = QN['nfire'].get(li, 0) + 1; return o
        return None
    return h
def _hp(li):
    def h(mod, inp, out):
        if QN['capP'] is not None: QN['capP'][li] = out.detach().reshape(-1, out.shape[-1]).clone()
        s = QN['srcP']
        if s is not None and li in s:
            o = out.clone(); vv = o.view(-1, o.shape[-1]); m = QN['mask']; assert vv.shape == s[li].shape
            vv[m] = s[li][m].to(vv.dtype); return o
        return None
    return h
for _li in FULL:
    lm.layers[_li].self_attn.q_norm.register_forward_hook(_hq(_li)); lm.layers[_li].self_attn.q_proj.register_forward_hook(_hp(_li))
def run(cache, mp, sid, att=None, capture=False, src=None, srcP=None, mask=None):
    QN.update(cap={} if capture else None, capP={} if capture else None, src=src, srcP=srcP, mask=mask)
    try: r = apass(cache, mp, sid, att=att)
    finally: c_, cp_ = QN['cap'], QN['capP']; QN.update(cap=None, capP=None, src=None, srcP=None, mask=None)
    if capture: r['q'] = c_; r['qp'] = cp_
    return r
def kid3(S, evk_idx):   # 0 prefix, 1 non-evidence video chunk, 2 evidence chunk (indices into S['ks'])
    N = S['spans'][-1][1]; kid = torch.ones(N, dtype=torch.long, device=DEV); kid[:S['spans'][0][0]] = 0
    for j in evk_idx: a, b = S['spans'][j]; kid[a:b] = 2
    return kid
LSETS = {'L15_19_23': [15, 19, 23], 'all8': list(FULL), 'L15': [15], 'L23': [23]}
pre_q, post_q = qprefix()
def cpu_full(v):
    V = Vid(v, all_frames=True); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return V, Bc
def masks(x, sid):
    full = sid.tolist(); a = proc.tokenizer.encode('\n' + qtext(x), add_special_tokens=False); n = 0
    while n < min(len(a), len(full)) and a[n] == full[n]: n += 1
    L = len(full); qo = torch.zeros(L, dtype=torch.bool, device=DEV); qo[:n] = True
    return dict(all=torch.ones(L, dtype=torch.bool, device=DEV), qo=qo, tail=~qo), n
def randclip(i, ks, x, nC):
    n = len(ks); a, b = float(x['ev_a']), float(x['ev_b']); rg = random.Random(f'ovo60:{i}')
    far = [s for s in range(0, nC - n + 1) if s + n <= a - 30 or s >= b + 30]
    if not far: far = [s for s in range(0, nC - n + 1) if s + n <= ks[0] or s > ks[-1]]
    if not far: return None
    s = rg.choice(far); return list(range(s, s + n))
def one_video(vi, v, fut):
    qs = [i for i in QS if QALL[i]['video_rel'] == v and i not in DONE and QALL[i]['ev_a'] is not None]
    t0 = time.time(); V, Bc = fut.pop(v).result()
    if vi + 1 < len(vids): fut[vids[vi + 1]] = EX.submit(cpu_full, vids[vi + 1])
    nC = V.nC; i0 = VALL.index(v); cand = [VALL[(i0 + j) % len(VALL)] for j in range(1, len(VALL))]
    S = build_gpu(Bc); S['ks'] = Bc['ks']; del Bc; assert S['post'] == post_q; tdec = time.time() - t0
    cache, mp = prefill(S, args.block); tpre = time.time() - t0 - tdec
    if args.smoke: print('MEM after prefill GB %.1f (peak %.1f), tokens %d' % (torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9, S['spans'][-1][1]), flush=True)
    if args.smoke: qs = sorted(qs, key=lambda i: (QS[i]['grp'] != 'D1', i))[:args.smoke]
    for qi, i in enumerate(qs):
        t1 = time.time(); x = QALL[i]; sid = suffix(x, S['post']); ks, evk = clipks(x, nC); M, nqo = masks(x, sid)
        donor = next(u for u in cand if VNC[u] > max(ks)); Dv = Vid(donor, wh=(V.W, V.H)); rks = randclip(i, ks, x, nC)
        src = {}; base = {}
        for nm in ('own', 'rand', 'other'):
            if nm == 'rand' and rks is None: continue
            kk = rks if nm == 'rand' else ks
            fr = V.frames(kk) if nm != 'other' else Dv.frames([k % Dv.nC for k in kk])
            Sc = build(fr, kk, nC); cc, mpc = prefill(Sc, args.block)
            ev_idx = [j for j, k in enumerate(kk) if k in set(evk)] if nm != 'rand' else []
            r = run(cc, mpc, sid, att=dict(kid=kid3(Sc, ev_idx), nseg=3), capture=True)
            src[nm] = (r['q'], r['qp']); base[nm] = dict(lg=R4(r['lg']), am=r['att']['mean'].half().numpy(), al=r['att']['last'].half().numpy())
            del cc, Sc, r; torch.cuda.empty_cache()
        kidF = kid3(S, evk); att = dict(kid=kidF, nseg=3)
        rN = run(cache, mp, sid, att=att, capture=True); qF = (rN['q'], rN['qp'])
        cond = {'none': dict(lg=R4(rN['lg']), am=rN['att']['mean'].half().numpy(), al=rN['att']['last'].half().numpy())}
        rR = apass(cache, mp, suffix(rot(x), S['post'])); cond['none_rot'] = dict(lg=R4(np.roll(rR['lg'].numpy(), 1)))
        def go(name, nm, layers, scope, gate=False, withatt=True):
            q, qp = src[nm] if nm != 'self' else qF
            kw = dict(srcP={li: qp[li] for li in layers}) if gate else dict(src={li: q[li] for li in layers})
            QN['nfire'] = {}
            r = run(cache, mp, sid, att=att if withatt else None, mask=M[scope], **kw)
            if not gate: assert set(QN['nfire']) == set(layers), (name, QN['nfire'])
            d = dict(lg=R4(r['lg']))
            if withatt: d['am'] = r['att']['mean'].half().numpy(); d['al'] = r['att']['last'].half().numpy()
            cond[name] = d
        if qi < 2: go('self_all8_all', 'self', LSETS['all8'], 'all', withatt=False)
        for nm in src:
            for ln, layers in LSETS.items():
                go(f'{nm}_{ln}_all', nm, layers, 'all', withatt=ln in ('all8', 'L15_19_23'))
            for sc in ('qo', 'tail'): go(f'{nm}_all8_{sc}', nm, LSETS['all8'], sc, withatt=False)
            if nm != 'other': go(f'{nm}_all8_all_gate', nm, LSETS['all8'], 'all', gate=True, withatt=False)
        if qi < 2:
            print('CHECK', i, 'self swap equal none', cond['self_all8_all']['lg'] == cond['none']['lg'], cond['none']['lg'], cond['self_all8_all']['lg'], flush=True)
            print('CHECK qo tokens', repr(proc.tokenizer.decode(sid[:nqo].tolist())[:80]), '... | tail', repr(proc.tokenizer.decode(sid[nqo:].tolist())), flush=True)
            dq = {li: float((src['own'][0][li].float() - qF[0][li].float()).norm() / qF[0][li].float().norm()) for li in (15, 19, 23)}
            print('CHECK rel diff own vs full query', {k: round(u, 3) for k, u in dq.items()}, 'own lg', base['own']['lg'], 'own_all8_all', cond['own_all8_all']['lg'], flush=True)
        names = [n for n in cond if 'am' in cond[n]]; bn = list(base)
        np.savez_compressed(f'{NPZ}/{i}.npz', cond=np.array(names), am=np.stack([cond[n].pop('am') for n in names]), al=np.stack([cond[n].pop('al') for n in names]),
                            base=np.array(bn), bam=np.stack([base[n].pop('am') for n in bn]), bal=np.stack([base[n].pop('al') for n in bn]))
        row = dict(id=i, video=v, grp=QS[i]['grp'], match=QS[i].get('match'), task=x['task'], gt=x['gt'], nC=nC, ks=[ks[0], ks[-1]], evk=[evk[0], evk[-1]],
                   rks=[rks[0], rks[-1]] if rks else None, donor=donor, L=len(sid), nqo=nqo, base={n: base[n]['lg'] for n in base},
                   cond={n: cond[n]['lg'] for n in cond}, sec_prefill_video=round(tpre, 1), sec_q=round(time.time() - t1, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush(); del src, rN, rR, qF; torch.cuda.empty_cache()
        if args.smoke: print('q', i, 'sec', row['sec_q'], 'GB peak', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    print(vi + 1, '/', len(vids), v, 'chunks', nC, 'prefill s', round(tpre, 1), 'total s', round(time.time() - t0, 1), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    del cache, S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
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
