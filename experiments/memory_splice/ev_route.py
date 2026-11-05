"""QA check of online merge rules (interrupted splices, total 576 = 4 units x 16 + raw 512). One base-model stream; every rule uses the same
compressor (QA-only writer c6_time, exact merge) and differs only in which unit each evicted chunk goes to. Routing feature = mean visual state of the
chunk at a full-attention layer input (optionally centered by the running mean of the stream). Conditions per rule: memory alone, memory + raw 512,
memory + raw 512 without evidence details; plus raw 512/576 and window only. Also logs, per ask, whether both evidence visits share a unit and the
evidence unit's coverage and purity."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=5); ap.add_argument('--rules')
ap.add_argument('--samples', default='data/interrupt_test.json')
args = ap.parse_args(); sys.argv = [sys.argv[0]]; os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc4 import *
from memc4 import _att
W = 4096; CH = 16; DISTS = [120, 240, 480]; B = 576; m, K = 16, 4; CAPR = B - m * K
st = torch.load('runs/c6_time/ckpt.pt', map_location='cpu', weights_only=False); writer = Writer4(m=m, K=K, route='time', merge='exact', span=2).to(DEV)
print(writer.load_state_dict(st['writer'], strict=False), flush=True); writer.eval()
RULES = json.loads(open(args.rules).read())          # list of dict(name, rule, layer, tau, lam, center, K, ckpt)
WRS = {'runs/c6_time/ckpt.pt': writer}
for r_ in RULES:
    ck = r_.get('ckpt')
    if ck and ck not in WRS:
        w_ = Writer4(m=m, K=r_.get('K', K), route='time', merge='exact', span=2).to(DEV); print(ck, w_.load_state_dict(torch.load(ck, map_location='cpu', weights_only=False)['writer'], strict=False), flush=True); w_.eval(); WRS[ck] = w_
def nrm(x): return x / (x.norm() + 1e-8)
class Routed:
    def __init__(s, cfg): s.c = cfg; s.items = []; s.mu = None; s.n = 0; s.K = cfg.get('K', K); s.prevf = None; s.w = WRS[cfg.get('ckpt', 'runs/c6_time/ckpt.pt')]
    def rep(s, it): x = it['fs'] / it['count']; return nrm(x - s.mu if s.c.get('center') else x)
    def new(s, p, z, f, pos, ch): s.items.append(dict(p=p, z=z, tok=s.w.adapt(p), fs=f.clone(), pos=pos, count=1, mem=[ch]))
    def into(s, it, p, z, f, pos, ch):
        it['p'], it['z'] = s.w.combine(it['p'], it['z'], p, z); it['tok'] = s.w.adapt(it['p']); it['fs'] += f; it['pos'] = max(it['pos'], pos); it['count'] += 1; it['mem'].append(ch)
    def pair(s):
        U = s.items; n = len(U); r = s.c['rule']
        if r == 'time':
            cnt = [U[i]['count'] + U[i + 1]['count'] for i in range(n - 1)]; i = int(np.argmin(cnt)); j = i + 1
        else:
            R = torch.stack([s.rep(u) for u in U]); Sm = R @ R.T; Sm.fill_diagonal_(-9)
            if s.c.get('lam'): sz = torch.tensor([float(u['count']) for u in U], device=DEV); Sm = Sm - s.c['lam'] * torch.log(sz[:, None] + sz[None, :])
            if r in ('agg_adj', 'adj_thr'):
                order = np.argsort([min(u['mem']) for u in U]); M = torch.full_like(Sm, -1e9)
                for a, b in zip(order[:-1], order[1:]): M[a, b] = M[b, a] = Sm[a, b]
                Sm = M
            i, j = divmod(int(Sm.argmax()), n); i, j = min(i, j), max(i, j)
        a, b = U[i], U[j]; a['p'], a['z'] = s.w.combine(a['p'], a['z'], b['p'], b['z']); a['tok'] = s.w.adapt(a['p']); a['fs'] += b['fs']; a['pos'] = max(a['pos'], b['pos'])
        a['count'] += b['count']; a['mem'] += b['mem']; U.pop(j)
    def write_oracle(s, p, z, f, pos, ch):
        g = ('ev' if s.c['rule'] == 'oracle_ev' else f'v{s.visit.get(ch, 1)}') if ch in s.evs else 'rest'
        n_or = 1 if s.c['rule'] == 'oracle_ev' else 2
        if g != 'rest':
            it = [u for u in s.items if u.get('g') == g]
            if it: return s.into(it[0], p, z, f, pos, ch)
            s.new(p, z, f, pos, ch); s.items[-1]['g'] = g
            while len(s.items) > s.K and len([u for u in s.items if u.get('g') == 'rest']) >= 2: s.pair_rest()
            return
        rest = [u for u in s.items if u.get('g') == 'rest']
        if rest and rest[-1]['count'] < 2: return s.into(rest[-1], p, z, f, pos, ch)
        if len(rest) >= s.K - n_or: s.pair_rest()
        s.new(p, z, f, pos, ch); s.items[-1]['g'] = 'rest'
    def pair_rest(s):
        R = [u for u in s.items if u.get('g') == 'rest']; cnt = [R[i]['count'] + R[i + 1]['count'] for i in range(len(R) - 1)]; i = int(np.argmin(cnt)); a, b = R[i], R[i + 1]
        a['p'], a['z'] = s.w.combine(a['p'], a['z'], b['p'], b['z']); a['tok'] = s.w.adapt(a['p']); a['fs'] += b['fs']; a['pos'] = max(a['pos'], b['pos']); a['count'] += b['count']; a['mem'] += b['mem']
        s.items = [u for u in s.items if u is not b]
    def write(s, H, pos, ch):
        p, z = s.w.compress_acc(H); f = H[s.c.get('layer', 7)].float().mean(0); s.n += 1; s.mu = f.clone() if s.mu is None else s.mu + (f - s.mu) / s.n; U = s.items; r = s.c['rule']
        if r == 'bound_det':
            prev = s.prevf; s.prevf = f
            if U and prev is not None and 1 - float(nrm(prev) @ nrm(f)) <= s.c['delta']: return s.into(U[-1], p, z, f, pos, ch)
            if U and len(U) >= s.K:
                if s.c.get('pairsel') == 'count':
                    cnt = [U[i]['count'] + U[i + 1]['count'] for i in range(len(U) - 1)]; i = int(np.argmin(cnt))
                else:
                    R = torch.stack([s.rep(u) for u in U]); i = int(np.argmax([float(R[i] @ R[i + 1]) for i in range(len(U) - 1)]))
                a, b = U[i], U[i + 1]
                a['p'], a['z'] = s.w.combine(a['p'], a['z'], b['p'], b['z']); a['tok'] = s.w.adapt(a['p']); a['fs'] += b['fs']; a['pos'] = max(a['pos'], b['pos']); a['count'] += b['count']; a['mem'] += b['mem']
                s.items = [u for u in U if u is not b]
            return s.new(p, z, f, pos, ch)
        if r == 'oracle_bound':
            if U and s.segof.get(ch) == s.segof.get(U[-1]['mem'][-1]): return s.into(U[-1], p, z, f, pos, ch)
            if U and len(U) >= s.K:
                cnt = [U[i]['count'] + U[i + 1]['count'] for i in range(len(U) - 1)]; i = int(np.argmin(cnt)); a, b = U[i], U[i + 1]
                a['p'], a['z'] = s.w.combine(a['p'], a['z'], b['p'], b['z']); a['tok'] = s.w.adapt(a['p']); a['fs'] += b['fs']; a['pos'] = max(a['pos'], b['pos']); a['count'] += b['count']; a['mem'] += b['mem']
                s.items = [u for u in U if u is not b]
            return s.new(p, z, f, pos, ch)
        if r.startswith('oracle'): return s.write_oracle(p, z, f, pos, ch)
        if not U: return s.new(p, z, f, pos, ch)
        if r == 'time' and U[-1]['count'] < 2: return s.into(U[-1], p, z, f, pos, ch)
        if r == 'adj_thr':
            fc = nrm(f - s.mu if s.c.get('center') else f)
            if float(s.rep(U[-1]) @ fc) > s.c['tau']: return s.into(U[-1], p, z, f, pos, ch)
        if r == 'thr':
            fc = nrm(f - s.mu if s.c.get('center') else f); sims = torch.stack([s.rep(u) @ fc for u in U]); j = int(sims.argmax())
            if float(sims[j]) > s.c['tau']: return s.into(U[j], p, z, f, pos, ch)
        if len(U) >= s.K: s.pair()
        s.new(p, z, f, pos, ch)
    def kv(s): return s.w.kv(dict(items=s.items)) if s.items else None
ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts == args.part]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a')
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; seed_of(s['qid']); P = S['P']; EVC = all_ev_chunks(s); evs = set(EVC)
    asks = {}
    for d in DISTS:
        k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    T0, iv, vis = 0, [], {}
    for seg in s['segments']:
        n_ = len(np.arange(seg['start'] + 0.5, seg['end'], 1.0))
        if n_ == 0: continue
        if seg['role'] == 'evidence': vis[seg['video']] = vis.get(seg['video'], 0) + 1; iv.append((T0, T0 + n_, vis[seg['video']]))
        T0 += n_
    T1, ivs = 0, []
    for j_, seg in enumerate(s['segments']):
        n_ = len(np.arange(seg['start'] + 0.5, seg['end'], 1.0))
        if n_: ivs.append((T1, T1 + n_, j_)); T1 += n_
    segof = {c_: max(ivs, key=lambda x: max(0, min(c_ * CH + CH, x[1]) - max(c_ * CH, x[0])))[2] for c_ in range(nC)}
    visit = {c_: v for c_ in EVC for a, b, v in iv if a < min(T0, c_ * CH + CH) and c_ * CH < b}
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], res={}, route={})
    RAWS = {cp: RawStore(cp, 'chunk') for cp in sorted({B, CAPR} | {B - m * r_.get('K', K) for r_ in RULES})}; rawB = RAWS[B]; rawC = RAWS[CAPR]; RT = {r['name']: Routed(r) for r in RULES}
    for rt in RT.values(): rt.evs = evs; rt.visit = visit; rt.segof = segof
    with torch.no_grad():
        cache = fwd(S, 0, P, None); win = []; use = {}; Hs = {}
        for k in range(nC):
            a_, b_ = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; H = CAP['H']; Hs[k] = H
            win.append((k, b_ - a_)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + _att(queries(H, li, S['pos'][:, :, a_:b_], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]; pend = []
                for kk in gone:
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); tp = u.topk(max(1, round(0.10 * (o1 - o0)))); idx = tp.indices + o0
                    pend.append((kk, [cache.layers[li].keys[:, :, idx].clone() for li in FULL], [cache.layers[li].values[:, :, idx].clone() for li in FULL], tp.values))
                apply_keep(cache, win, keep, P); win = keep
                for kk, Kr, Vr, sv in pend:
                    Hk = Hs.pop(kk)
                    for rt in RT.values(): rt.write(Hk, maxpos(S, kk), kk)
                    for stt in RAWS.values(): stt.add(Kr, Vr, sv, kk, kk)
            for d in asks.get(k, []):
                mp = maxpos(S, k)
                def Lg(m_):
                    c1 = copy.deepcopy(cache); set_mem(c1, m_); return answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
                r = rec['res'].setdefault(str(d), {}); r['window only'] = Lg(None)
                for cp, stt in RAWS.items(): r[f'raw {cp}'] = Lg(stt.kv()); r[f'raw {cp} without evidence details'] = Lg(stt.kv_without(EVC))
                for nm, rt in RT.items():
                    cp = B - m * rt.K; mem = rt.kv(); r[f'{nm}: memory'] = Lg(mem); r[f'{nm}: memory + raw {cp}'] = Lg(catkv([mem, RAWS[cp].kv()])); r[f'{nm}: memory + raw {cp} without evidence details'] = Lg(catkv([mem, RAWS[cp].kv_without(EVC)]))
                    ev_in = [c_ for c_ in EVC if any(c_ in it['mem'] for it in rt.items)]
                    if ev_in:
                        cnt = [sum(1 for c_ in it['mem'] if c_ in evs) for it in rt.items]; j = int(np.argmax(cnt)); uj = rt.items[j]
                        lab = {c_: i for i, it in enumerate(rt.items) for c_ in it['mem']}; v1 = {lab[c_] for c_ in ev_in if visit.get(c_) == 1}; v2 = {lab[c_] for c_ in ev_in if visit.get(c_) == 2}
                        rec['route'].setdefault(str(d), {})[nm] = dict(cov=cnt[j] / len(ev_in), pur=cnt[j] / uj['count'], visits_same=(None if not (v1 and v2) else int(len(v1 & v2) > 0)), sizes=sorted([it['count'] for it in rt.items], reverse=True))
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); print(s['qid'], rec['sec'], flush=True)
    del cache, S, RAWS, rawB, rawC, RT; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
