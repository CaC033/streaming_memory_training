"""Upper-bound check: route 'merge vs new' by the true merge cost instead of a cosine threshold.
Cost of storing a set of chunks S as one memory unit U = sum over sampled queries of the newest chunk (later than every evicted chunk) of
  mass_q(S) * ||attn_out(q, U) - attn_out(q, raw KV of S)||^2 / ||attn_out(q, raw KV of S)||^2, averaged over the chosen full-attention layers,
where mass_q(S) = attention mass q puts on S among (window KV + raw KV of all evicted chunks). Merging is free of a threshold: open a new unit while
fewer than K exist, otherwise take the cheapest merge (new chunk into a unit, or two units together + new unit). Oracle = keeps raw KV of all evicted
chunks to compute costs (not available online). Compressor = a trained Writer4 checkpoint; QA conditions as eval_c4 (raw 512 with / without evidence)."""
import os, sys, json, time, math, copy, argparse, itertools
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--samples', default='data/interrupt_test.json'); ap.add_argument('--out'); ap.add_argument('--ckpt', default='runs/c6_sem/ckpt.pt')
ap.add_argument('--route', default='oracle'); ap.add_argument('--layers', default='all'); ap.add_argument('--K', type=int, default=4); ap.add_argument('--nq', type=int, default=64)
ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=5); ap.add_argument('--dists', default='120,240,480'); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc4 import *
from memc4 import _att
from sklearn.metrics import adjusted_rand_score as ARI
st = torch.load(args.ckpt, map_location='cpu', weights_only=False); a = st.get('args', {})
writer = Writer4(m=a.get('m', 16), K=args.K, route='time' if args.route == 'time' else 'cosine', merge='exact', span=a.get('span', 2)).to(DEV)
print('load', writer.load_state_dict(st['writer'], strict=False), 'route', args.route, 'layers', args.layers, 'K', args.K, flush=True); writer.eval()
LI = list(range(len(FULL))) if args.layers == 'all' else list(range(len(FULL) // 2, len(FULL)))       # deep = last half of the full-attention layers
W = 4096; CH = 16; DISTS = [int(x) for x in args.dists.split(',')]
PS = [int(x) for x in args.parts.split(',')]; ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
if args.limit: samples = samples[:args.limit]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a'); prev_items = None

def unit_kv(p, z, pos):
    return writer.kv(dict(items=[dict(tok=writer.adapt(p), pos=pos)]))
def attn_out(q, K, V):      # q (1,Hq,n,d), K/V (1,Hk,N,d)
    rep = q.shape[1] // K.shape[1]; K = K.repeat_interleave(rep, 1).float(); V = V.repeat_interleave(rep, 1).float()
    return torch.softmax(q.float() @ K.transpose(-1, -2) / math.sqrt(q.shape[-1]), -1) @ V
class Ctx:
    """Per-step oracle context: queries of the newest chunk and their attention mass on each evicted chunk."""
    def __init__(self, H, posq, cache, RAWKV):
        self.q = {i: queries(H, FULL[i], posq, n=args.nq) for i in LI}; self.mass = {}
        chunks = sorted(RAWKV)
        for i in LI:
            Kw = cache.layers[FULL[i]].keys; Ks = [RAWKV[c][i][0] for c in chunks]
            A = _att(self.q[i], torch.cat([Kw] + Ks, 2))                    # (Hq, n, Nw + Nraw)
            off = Kw.shape[2]; mm = {}
            for c, Kc in zip(chunks, Ks): mm[c] = A[:, :, off:off + Kc.shape[2]].sum(-1).mean(0); off += Kc.shape[2]   # (n,)
            self.mass[i] = mm
        self.memo = {}
    def cost(self, members, p, z, pos, RAWKV):
        key = (tuple(sorted(members)), float(z.sum()))
        if key in self.memo: return self.memo[key]
        U = unit_kv(p, z, pos); tot = 0.0
        for i in LI:
            Ks = torch.cat([RAWKV[c][i][0] for c in members], 2); Vs = torch.cat([RAWKV[c][i][1] for c in members], 2)
            o_raw = attn_out(self.q[i], Ks, Vs); o_u = attn_out(self.q[i], U[i][0], U[i][1])
            err = ((o_u - o_raw) ** 2).sum(-1) / ((o_raw ** 2).sum(-1) + 1e-6)          # (1, Hq, n)
            m = sum(self.mass[i][c] for c in members)                                   # (n,)
            tot += float((err.mean((0, 1)) * m).sum())
        self.memo[key] = tot / len(LI); return self.memo[key]

def oracle_write(bank, H, pos, step, kk, ctx, RAWKV, log):
    items = bank['items']; p, z = writer.compress_acc(H); c = writer.adapt(p)
    def new(): writer.uid += 1; return dict(tok=c, p=p, z=z, pos=pos, last=step, count=1, uid=writer.uid, members=[kk])
    if len(items) < args.K: items.append(new()); log.append('new'); return
    sep = {j: ctx.cost(it['members'], it['p'], it['z'], it['pos'], RAWKV) for j, it in enumerate(items)}
    c_new = ctx.cost([kk], p, z, pos, RAWKV); best = None
    for j, it in enumerate(items):                                    # new chunk into unit j
        pm, zm = writer.combine(it['p'], it['z'], p, z); d = ctx.cost(it['members'] + [kk], pm, zm, max(pos, it['pos']), RAWKV) - sep[j] - c_new
        if best is None or d < best[0]: best = (d, 'into', j, pm, zm)
    for i, j in itertools.combinations(range(len(items)), 2):        # two units together, new chunk alone
        A, B = items[i], items[j]; pm, zm = writer.combine(A['p'], A['z'], B['p'], B['z'])
        d = ctx.cost(A['members'] + B['members'], pm, zm, max(A['pos'], B['pos']), RAWKV) - sep[i] - sep[j]
        if d < best[0]: best = (d, 'pair', (i, j), pm, zm)
    if best[1] == 'into':
        it = items[best[2]]; it.update(p=best[3], z=best[4], tok=writer.adapt(best[3]), pos=max(pos, it['pos']), count=it['count'] + 1, members=it['members'] + [kk]); log.append('merge')
        return it['uid']
    i, j = best[2]; A, B = items[i], items[j]
    A.update(p=best[3], z=best[4], tok=writer.adapt(best[3]), pos=max(A['pos'], B['pos']), count=A['count'] + B['count'], members=A['members'] + B['members'])
    bank.setdefault('relabel', []).append((B['uid'], A['uid'])); items.pop(j); items.append(new()); log.append('pair')

def chunk_src(s):
    lab = []
    for seg in s['segments']:
        n = len(np.arange(seg['start'] + 0.5, seg['end'], 1.0)); lab += [seg['video']] * n
    out = []
    for k in range((len(lab) + CH - 1) // CH):
        fr = lab[k * CH:(k + 1) * CH]; out.append(max(set(fr), key=fr.count))
    return out

for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; seed_of(s['qid']); P = S['P']
    EVC = all_ev_chunks(s); src = chunk_src(s); evv = [g['video'] for g in s['segments'] if g['role'] == 'evidence'][0]
    asks = {}
    for d in DISTS:
        k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], ev_all=EVC, res={}); log = []
    stores = {'chunk512': RawStore(512, 'chunk')}
    with torch.no_grad():
        c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0); bank = dict(items=[]); win = []; Hs = {}; mem = None; use = {}; RAWKV = {}
        for k in range(nC):
            a_, b_ = S['spans'][k]; cA = fwd(S, a_, b_, cA, [k])
            n = set_mem(cache, detach_mem(mem)); CAP['on'] = True; CAP['H'] = {}
            cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; strip_mem(cache, n); H = CAP['H']; Hs[k] = H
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
                    if args.route == 'oracle': RAWKV[kk] = [(cache.layers[li].keys[:, :, o0:o1].clone(), cache.layers[li].values[:, :, o0:o1].clone()) for li in FULL]
                apply_keep(cache, win, keep, P); win = keep
                ctx = Ctx(H, S['pos'][:, :, a_:b_], cache, RAWKV) if args.route == 'oracle' else None
                for kk, Kr, Vr, sv in pend:
                    if args.route == 'oracle': oracle_write(bank, Hs.pop(kk), maxpos(S, kk), k, kk, ctx, RAWKV, log)
                    else:
                        writer.write(bank, Hs.pop(kk), maxpos(S, kk), k, log); bank['items'][-1].setdefault('members', [])
                    stores['chunk512'].add(Kr, Vr, sv, kk, kk)
                if args.route != 'oracle':      # track members for the baseline routes via uid bookkeeping
                    pass
                mem = writer.kv(bank)
            for d in asks.get(k, []):
                mp = maxpos(S, k)
                def L(m_, base=cache):
                    c1 = copy.deepcopy(base); set_mem(c1, m_); return answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
                r = rec['res'].setdefault(str(d), {}); raw = stores['chunk512'].kv(); rw = stores['chunk512'].kv_without(EVC)
                r['full KV'] = L(None, cA); r['window only'] = L(None); r['memory'] = L(mem)
                r['raw 512'] = L(raw); r['memory + raw 512'] = L(catkv([mem, raw]))
                r['raw 512 without evidence details'] = L(rw); r['memory + raw 512 without evidence details'] = L(catkv([mem, rw]))
                if prev_items: r['other video memory + raw 512 without evidence details'] = L(catkv([kv_with_pos(writer, prev_items, [it['pos'] for it in bank['items']]), rw]))
                if args.route == 'oracle':
                    owner = {c_: it['uid'] for it in bank['items'] for c_ in it['members']}; ev = sorted(owner)
                    evit = {owner[c_] for c_ in EVC if c_ in owner}; memb = [c_ for c_ in ev if owner[c_] in evit]
                    r['routing'] = dict(ari=float(ARI([src[c_] for c_ in ev], [owner[c_] for c_ in ev])) if len(ev) > 1 else None,
                                        visits_share_item=float(len(evit) == 1) if evit else None, ev_item_purity=float(np.mean([src[c_] == evv for c_ in memb])) if memb else None,
                                        sizes=sorted([len(it['members']) for it in bank['items']], reverse=True))
    prev_items = [dict(tok=it['tok'].detach(), pos=it['pos']) for it in bank['items']]
    rec['sec'] = round(time.time() - t0, 1); rec['ops'] = {x: log.count(x) for x in set(log)}; fo.write(json.dumps(rec) + '\n'); fo.flush(); print(s['qid'], rec['sec'], rec['ops'], flush=True)
    del cache, cA, S, stores, RAWKV; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
