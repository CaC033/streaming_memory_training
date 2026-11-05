"""Does segmentation help decide WHICH details to drop? Fixed raw budget (256 / 512 tokens) + K=4 general units (Option C compressor, c6_sem weights).
Raw candidates = top 10% later-use tokens of each evicted chunk. Over the cap, tokens are dropped by one of four allocation rules (2 x 2):
  label = source chunk vs memory unit (segment);  quota = equal per label vs proportional to 'need'.
need of a chunk (computed once, when it is written): how badly the general unit it was written into reproduces its candidate details,
  = mean over 8 full-attention layers of relative error of attention outputs, probes = 32 queries of the chunk's own tokens:
  ||attn(q, unit KV) - attn(q, candidate raw KV)||^2 / ||attn(q, candidate raw KV)||^2.  need of a segment = sum over its chunks.
No details are removed by hand: evidence details are lost only through the budget. Routing: semantic (cosine) or fixed-time units."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--samples', default='data/interrupt_test.json'); ap.add_argument('--out'); ap.add_argument('--ckpt', default='runs/c6_sem/ckpt.pt')
ap.add_argument('--route', default='cosine'); ap.add_argument('--K', type=int, default=4); ap.add_argument('--caps', default='256,512')
ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=5); ap.add_argument('--dists', default='120,240,480'); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc4 import *
from memc4 import _att
st = torch.load(args.ckpt, map_location='cpu', weights_only=False); a = st.get('args', {})
writer = Writer4(m=a.get('m', 16), K=args.K, route=args.route, merge='exact', span=a.get('span', 2)).to(DEV)
print('load', writer.load_state_dict(st['writer'], strict=False), 'route', args.route, flush=True); writer.eval()
W = 4096; CH = 16; DISTS = [int(x) for x in args.dists.split(',')]; CAPS = [int(x) for x in args.caps.split(',')]
PS = [int(x) for x in args.parts.split(',')]; ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
if args.limit: samples = samples[:args.limit]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a')

class Store(RawStore):
    """mode 'chunk' or 'seg' labels; weighted=True -> quota proportional to label need (water-filling with caps at label size)."""
    def __init__(self, cap, mode, weighted, need, label_of):
        super().__init__(cap, mode); self.weighted, self.need, self.label_of = weighted, need, label_of
    def prune(self):
        N = len(self.s)
        if N <= self.cap: return
        labs, cnt = self.u.unique(return_counts=True); labs = labs.tolist(); cnt = cnt.tolist()
        if self.weighted:
            w = [max(1e-6, sum(v for c_, v in self.need.items() if (self.label_of.get(c_, c_) if self.mode == 'seg' else c_) == lb)) for lb in labs]
        else: w = [1.0] * len(labs)
        quota = {lb: 0 for lb in labs}; left = self.cap; active = set(range(len(labs)))
        while left > 0 and active:                      # proportional water-filling
            tw = sum(w[i] for i in active); give = {i: left * w[i] / tw for i in active}; used = 0; full = set()
            for i in active:
                g = min(cnt[i] - quota[labs[i]], int(math.floor(give[i])))
                quota[labs[i]] += g; used += g
                if quota[labs[i]] >= cnt[i]: full.add(i)
            if used == 0:
                for i in sorted(active, key=lambda i: -w[i]):
                    if left - used <= 0: break
                    if quota[labs[i]] < cnt[i]: quota[labs[i]] += 1; used += 1
                    if quota[labs[i]] >= cnt[i]: full.add(i)
            left -= used; active -= full
        keep = torch.zeros(N, dtype=torch.bool, device=DEV)
        for lb in labs:
            if quota[lb] <= 0: continue
            idx = (self.u == lb).nonzero().squeeze(1); keep[idx[self.s[idx].topk(min(quota[lb], len(idx))).indices]] = True
        idx = keep.nonzero().squeeze(1)
        self.K = [k[:, :, idx] for k in self.K]; self.V = [v[:, :, idx] for v in self.V]; self.s = self.s[idx]; self.u = self.u[idx]; self.ch = self.ch[idx]

def attn_out(q, K, V):
    rep = q.shape[1] // K.shape[1]; K = K.repeat_interleave(rep, 1).float(); V = V.repeat_interleave(rep, 1).float()
    return torch.softmax(q.float() @ K.transpose(-1, -2) / math.sqrt(q.shape[-1]), -1) @ V

for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; seed_of(s['qid']); P = S['P']; EVC = set(all_ev_chunks(s))
    asks = {}
    for d in DISTS:
        k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], res={}); need = {}; label_of = {}
    POL = [('chunk', False), ('chunk', True), ('seg', False), ('seg', True)]
    stores = {(cp, md, wt): Store(cp, md, wt, need, label_of) for cp in CAPS for md, wt in POL}
    with torch.no_grad():
        c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0); bank = dict(items=[]); win = []; Hs = {}; mem = None; use = {}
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
                    spans = S['pos'][:, :, S['spans'][kk][0]:S['spans'][kk][1]]
                    pend.append((kk, [cache.layers[li].keys[:, :, idx].clone() for li in FULL], [cache.layers[li].values[:, :, idx].clone() for li in FULL], tp.values, spans))
                apply_keep(cache, win, keep, P); win = keep
                for kk, Kr, Vr, sv, spans in pend:
                    Hk = Hs.pop(kk); uid = writer.write(bank, Hk, maxpos(S, kk), k)
                    for x, y in bank.pop('relabel', []):
                        for c_ in list(label_of):
                            if label_of[c_] == x: label_of[c_] = y
                        for stt in stores.values():
                            if stt.mode == 'seg': stt.relabel(x, y)
                    label_of[kk] = uid
                    it = [i for i in bank['items'] if i['uid'] == uid][0]; U = writer.kv(dict(items=[it])); e = 0.0
                    for i, li in enumerate(FULL):
                        pq = queries(Hk, li, spans, n=32); o_r = attn_out(pq, Kr[i], Vr[i]); o_u = attn_out(pq, U[i][0], U[i][1])
                        e += float((((o_u - o_r) ** 2).sum(-1) / ((o_r ** 2).sum(-1) + 1e-6)).mean())
                    need[kk] = e / len(FULL)
                    for (cp, md, wt), stt in stores.items(): stt.add(Kr, Vr, sv, uid if md == 'seg' else kk, kk)
                mem = writer.kv(bank)
            for d in asks.get(k, []):
                mp = maxpos(S, k)
                def L(m_, base=cache):
                    c1 = copy.deepcopy(base); set_mem(c1, m_); return answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
                r = rec['res'].setdefault(str(d), {}); r['full KV'] = L(None, cA); r['window only'] = L(None); r['memory'] = L(mem); nev = {}
                for (cp, md, wt), stt in stores.items():
                    nm = f"raw {cp}, {'per source chunk' if md == 'chunk' else 'per segment'}, {'by need' if wt else 'equal quota'}"
                    r['memory + ' + nm] = L(catkv([mem, stt.kv()])); nev[nm] = stt.n_from(EVC)
                    if md == 'chunk' and not wt: r[nm] = L(stt.kv())
                r['n'] = dict(evidence_tokens_kept=nev, items=len(bank['items']), need_ev=float(np.mean([need[c_] for c_ in EVC if c_ in need])) if any(c_ in need for c_ in EVC) else None,
                              need_other=float(np.mean([v for c_, v in need.items() if c_ not in EVC])) if need else None)
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); print(s['qid'], rec['sec'], flush=True)
    del cache, cA, S, stores; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
