"""Complementary vs overlapping fusion on interrupted splices (fixed total 576 = 4 units x 16 + raw 512, vs raw 576).
Base-model stream (memory not shown to later chunks), so all writers share one stream. Complementary: the general memory holds only tokens that are
not raw candidates, plus tokens the raw store later drops (exact merge). Without evidence details: overlapping = remove them; complementary = fold them
into their units (the general memory takes over what the details lose)."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--samples', default='data/interrupt_test.json'); ap.add_argument('--out'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=5)
args = ap.parse_args(); sys.argv = [sys.argv[0]]; os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc4 import *
from memc4 import _att
W = 4096; CH = 16; DISTS = [120, 240, 480]; B = 576
CFG = [('QA-only', 'runs/c6_time/ckpt.pt'), ('reconstruction', 'runs/rec16/ckpt.pt'), ('joint reconstruction', 'runs/jrec16/ckpt.pt')]; m, K = 16, 4; CAPR = B - m * K
WR = {}
for name, ck in CFG:
    st = torch.load(ck, map_location='cpu', weights_only=False)
    for mode in ['overlapping']:
        w = Writer4(m=m, K=K, route='time', merge='exact', span=2).to(DEV); print(name, mode, w.load_state_dict(st['writer'], strict=False), flush=True); w.eval(); WR[(name, mode)] = w
class RawStoreH(RawStore):
    """Raw store that also keeps the captured hidden states of its tokens, so tokens it drops can be folded into their segment's general memory."""
    def add(self, K, V, s, lab, chunk=-1, Hrows=None):
        self.dropped = []
        if self.K is None: self.H = Hrows
        else: self.H = {li: torch.cat([self.H[li], Hrows[li]]) for li in FULL}
        RawStore.add(self, K, V, s, lab, chunk); return self.dropped
    def prune(self):
        N = len(self.s)
        if N <= self.cap: return
        old_ch = self.ch.clone(); old_H = self.H; old = (self.K, self.V, self.s, self.u)
        tag = torch.arange(N, device=DEV); self.s_tag = tag
        # reuse parent pruning on an index-carrying copy
        Kk, Vv = self.K, self.V; self.K = [tag.view(1, 1, -1, 1).float()]; self.V = [tag.view(1, 1, -1, 1).float()]
        RawStore.prune(self); kept = self.K[0].view(-1).long()
        self.K = [k[:, :, kept] for k in Kk]; self.V = [v[:, :, kept] for v in Vv]
        drop = torch.ones(N, dtype=torch.bool, device=DEV); drop[kept] = False; di = drop.nonzero().squeeze(1)
        self.dropped = [(int(c), {li: old_H[li][di[old_ch[di] == c]] for li in FULL}) for c in old_ch[di].unique().tolist()]
        self.H = {li: old_H[li][kept] for li in FULL}
def fold(w, bank, c2u, dropped):
    """Exact online-softmax merge of tokens dropped by the raw store into the unit that holds their chunk."""
    by = {}
    for c, Hr in dropped:
        u = c2u[c]; by.setdefault(u, []).append(Hr)
    for u, L in by.items():
        it = [x for x in bank['items'] if x['uid'] == u][0]; Hc = {li: torch.cat([h[li] for h in L]) for li in FULL}
        p2, z2 = w.compress_acc(Hc); it['p'], it['z'] = w.combine(it['p'], it['z'], p2, z2); it['tok'] = w.adapt(it['p'])
def bank_copy(bank): return dict(items=[dict(it) for it in bank['items']])
def folded_without(w, bank, c2u, raw, chunks):
    """Copy of the bank with the raw store's tokens from `chunks` folded into their units."""
    b2 = bank_copy(bank); dr = []
    for c in chunks:
        sel = (raw.ch == int(c)).nonzero().squeeze(1)
        if raw.K is not None and len(sel): dr.append((int(c), {li: raw.H[li][sel] for li in FULL}))
    if dr: fold(w, b2, c2u, dr)
    return b2
ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts == args.part]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a')
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; seed_of(s['qid']); P = S['P']; EVC = all_ev_chunks(s)
    asks = {}
    for d in DISTS:
        k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], res={})
    rawB = RawStore(B, 'chunk'); rawC = RawStoreH(CAPR, 'chunk'); banks = {nm: dict(items=[]) for nm in WR}; c2u = {nm: {} for nm in WR}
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
                    pend.append((kk, [cache.layers[li].keys[:, :, idx].clone() for li in FULL], [cache.layers[li].values[:, :, idx].clone() for li in FULL], tp.values, tp.indices))
                apply_keep(cache, win, keep, P); win = keep
                for kk, Kr, Vr, sv, ii in pend:
                    Hk = Hs.pop(kk); L_ = Hk[FULL[0]].shape[0]; msk = torch.ones(L_, dtype=torch.bool, device=DEV); msk[ii] = False
                    Hc = {li: Hk[li][msk] for li in FULL}; Hcand = {li: Hk[li][ii] for li in FULL}
                    for nm, w in WR.items():
                        uid = w.write(banks[nm], Hk if nm[1] == 'overlapping' else Hc, maxpos(S, kk), k); c2u[nm][kk] = uid
                        for a, b in banks[nm].pop('relabel', []):
                            for c in c2u[nm]:
                                if c2u[nm][c] == a: c2u[nm][c] = b
                    rawB.add(Kr, Vr, sv, kk, kk); dropped = rawC.add(Kr, Vr, sv, kk, kk, Hrows=Hcand)
                    for nm, w in WR.items():
                        if nm[1] == 'complementary' and dropped: fold(w, banks[nm], c2u[nm], dropped)
            for d in asks.get(k, []):
                mp = maxpos(S, k)
                def Lg(m_):
                    c1 = copy.deepcopy(cache); set_mem(c1, m_); return answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
                r = rec['res'].setdefault(str(d), {}); r['window only'] = Lg(None)
                r[f'raw {B}'] = Lg(rawB.kv()); r[f'raw {CAPR}'] = Lg(rawC.kv())
                r[f'raw {B} without evidence details'] = Lg(rawB.kv_without(EVC)); rw = rawC.kv_without(EVC); r[f'raw {CAPR} without evidence details'] = Lg(rw)
                for nm, w in WR.items():
                    mem = w.kv(banks[nm]); r[f'{nm[0]}, {nm[1]} memory + raw {CAPR}'] = Lg(catkv([mem, rawC.kv()]))
                    memw = mem if nm[1] == 'overlapping' else w.kv(folded_without(w, banks[nm], c2u[nm], rawC, EVC))
                    r[f'{nm[0]}, {nm[1]} memory + raw {CAPR} without evidence details'] = Lg(catkv([memw, rw]))
                r['n'] = dict(ev_raw_tokens=rawC.n_from(EVC))
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); print(s['qid'], rec['sec'], flush=True)
    del cache, S, rawB, rawC, banks; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
