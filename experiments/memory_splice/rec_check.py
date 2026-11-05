"""Check of the joint reconstruction objective: for rec16 (unit trained alone) and jrec16 (unit + surviving raw trained jointly), on the same
samples, the relative attention-output error of (a) unit alone, (b) unit + surviving raw of its chunks, (c) surviving raw alone, with the number of raw
tokens actually found per unit. Same probes and store as in training (raw cap 512, labelled by segment), evidence details kept."""
import os, sys, json, math, copy, random, types, numpy as np, torch
import torch.nn.functional as F
sys.argv = [sys.argv[0]]
from memc4 import *
from memc4 import _att
args = types.SimpleNamespace(nprobe=32)
def attn_stats(q, K, V):
    rep = q.shape[1] // K.shape[1]; K = K.repeat_interleave(rep, 1).float(); V = V.repeat_interleave(rep, 1).float()
    lg = q.float() @ K.transpose(-1, -2) / math.sqrt(q.shape[-1]); return torch.softmax(lg, -1) @ V, torch.logsumexp(lg, -1)
def stream_rec(S, writer, W, stores, stats):
    P = S['P']; nC = len(S['spans'])
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0)
    bank = dict(items=[]); win = []; Hs = {}; mem = None; use = {}; RAWKV = {}; PROBE = {}; owner = {}; H = None
    for k in range(nC):
        a_, b_ = S['spans'][k]; cA = fwd(S, a_, b_, cA, [k])
        n = set_mem(cache, detach_mem(mem)); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; strip_mem(cache, n); H = CAP['H']; Hs[k] = H
        win.append((k, b_ - a_)); off = P; pos_in = {}
        for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
        with torch.no_grad():
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + _att(queries(H, li, S['pos'][:, :, a_:b_], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
        keep = keep_recent(win, W)
        if len(keep) < len(win):
            gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]; pend = []
            with torch.no_grad():
                for kk in gone:
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); tp = u.topk(max(1, round(0.10 * (o1 - o0)))); idx = tp.indices + o0
                    pend.append((kk, [cache.layers[li].keys[:, :, idx].clone() for li in FULL], [cache.layers[li].values[:, :, idx].clone() for li in FULL], tp.values))
                    RAWKV[kk] = [(cache.layers[li].keys[:, :, o0:o1].clone(), cache.layers[li].values[:, :, o0:o1].clone()) for li in FULL]
                    sp = S['pos'][:, :, S['spans'][kk][0]:S['spans'][kk][1]]; PROBE[kk] = [queries(Hs[kk], li, sp, n=args.nprobe) for li in FULL]
            apply_keep(cache, win, keep, P); win = keep
            for kk, Kr, Vr, sv in pend:
                uid = writer.write(bank, Hs.pop(kk), maxpos(S, kk), k, stats)
                for x, y in bank.pop('relabel', []):
                    for c_ in owner:
                        if owner[c_] == x: owner[c_] = y
                    for st in stores.values():
                        if st.mode == 'seg': st.relabel(x, y)
                owner[kk] = uid
                for st in stores.values(): st.add(Kr, Vr, sv, uid if st.mode == 'seg' else kk, kk)
            mem = writer.kv(bank)
    # future probes: tokens of the last chunk (later than every evicted chunk)
    with torch.no_grad(): FUT = [queries(H, li, S['pos'][:, :, S['spans'][nC - 1][0]:S['spans'][nC - 1][1]], n=args.nprobe) for li in FULL]
    return cache, cA, bank, mem, RAWKV, PROBE, owner, FUT
def rec_loss(writer, bank, RAWKV, PROBE, owner, FUT, store=None, excl=()):
    """Unit + surviving raw details of its member chunks must reproduce, for own-token and future probes, the attention output and mass of the full chunks."""
    lo, lm_, errs = 0.0, 0.0, []
    for it in bank['items']:
        mem_ch = [c_ for c_ in RAWKV if owner.get(c_) == it['uid']]
        if not mem_ch: continue
        U = writer.kv(dict(items=[it])); sel = None
        if store is not None and store.K is not None:
            msk = torch.zeros(len(store.ch), dtype=torch.bool, device=DEV)
            for c_ in mem_ch:
                if c_ not in excl: msk |= store.ch == int(c_)
            sel = msk.nonzero().squeeze(1)
        for i in range(len(FULL)):
            Kr = torch.cat([RAWKV[c_][i][0] for c_ in mem_ch], 2); Vr = torch.cat([RAWKV[c_][i][1] for c_ in mem_ch], 2)
            q = torch.cat([PROBE[c_][i] for c_ in mem_ch] + [FUT[i]], 2)
            with torch.no_grad(): o_r, m_r = attn_stats(q, Kr, Vr)
            Ku, Vu = U[i]
            if sel is not None and len(sel): Ku = torch.cat([Ku, store.K[i][:, :, sel]], 2); Vu = torch.cat([Vu, store.V[i][:, :, sel]], 2)
            o_u, m_u = attn_stats(q, Ku, Vu)
            e = (((o_u - o_r) ** 2).sum(-1) / ((o_r ** 2).sum(-1) + 1e-6)).mean(); lo = lo + e; lm_ = lm_ + ((m_u - m_r) ** 2).mean(); errs.append(float(e))
    n = max(1, len(errs)); return lo / n, lm_ / n, (float(np.mean(errs)) if errs else float('nan'))

def errs(writer, bank, RAWKV, PROBE, owner, FUT, store):
    out = dict(unit=[], joint=[], raw=[], nraw=[], ntok=[])
    for it in bank['items']:
        mem_ch = [c_ for c_ in RAWKV if owner.get(c_) == it['uid']]
        if not mem_ch: continue
        U = writer.kv(dict(items=[it])); msk = torch.zeros(len(store.ch), dtype=torch.bool, device=DEV)
        for c_ in mem_ch: msk |= store.ch == int(c_)
        sel = msk.nonzero().squeeze(1); out['nraw'].append(int(len(sel))); out['ntok'].append(int(sum(RAWKV[c_][0][0].shape[2] for c_ in mem_ch)))
        for i in range(len(FULL)):
            Kr = torch.cat([RAWKV[c_][i][0] for c_ in mem_ch], 2); Vr = torch.cat([RAWKV[c_][i][1] for c_ in mem_ch], 2)
            q = torch.cat([PROBE[c_][i] for c_ in mem_ch] + [FUT[i]], 2); o_r, _ = attn_stats(q, Kr, Vr)
            rel = lambda o: float((((o - o_r) ** 2).sum(-1) / ((o_r ** 2).sum(-1) + 1e-6)).mean())
            out['unit'].append(rel(attn_stats(q, U[i][0], U[i][1])[0]))
            if len(sel):
                Kd, Vd = store.K[i][:, :, sel], store.V[i][:, :, sel]
                out['joint'].append(rel(attn_stats(q, torch.cat([U[i][0], Kd], 2), torch.cat([U[i][1], Vd], 2))[0])); out['raw'].append(rel(attn_stats(q, Kd, Vd)[0]))
    return out
WR = {}
for nm in ['rec16', 'jrec16']:
    st = torch.load(f'runs/{nm}/ckpt.pt', map_location='cpu', weights_only=False); w = Writer4(m=16, K=4, route='time', merge='exact', span=2).to(DEV)
    print(nm, w.load_state_dict(st['writer'], strict=False), 'kgate', float(w.kgate.mean()), 'vgate', float(w.vgate.mean()), flush=True); w.eval(); WR[nm] = w
q0 = WR['rec16'].Q.float(); q1 = WR['jrec16'].Q.float(); print('cosine between the two checkpoints learned queries', float(F.cosine_similarity(q0, q1, dim=-1).mean()), flush=True)
TR = [s for s in json.load(open('data/interrupt_train.json')) if s.get('post', 0) <= 240]; random.Random(0).shuffle(TR)
TE = json.load(open('data/interrupt_test.json'))
res = {}
for split, SS in [('train', TR[:20]), ('test', TE[:20])]:
    for s in SS:
        S = build_gpu(build_cpu(s))
        for nm, w in WR.items():
            seed_of(s['qid']); stores = dict(raw=RawStore(512, 'seg'))
            with torch.no_grad():
                cache, cA, bank, mem, RAWKV, PROBE, owner, FUT = stream_rec(S, w, 4096, stores, [])
                o = errs(w, bank, RAWKV, PROBE, owner, FUT, stores['raw'])
            for k, v in o.items(): res.setdefault((split, nm, k), []).extend(v)
            del cache, cA, bank, RAWKV, PROBE
        del S; torch.cuda.empty_cache()
out = {f'{a} | {b} | {c}': round(float(np.mean(v)), 4) if v else None for (a, b, c), v in res.items()}
json.dump(out, open('results/rec_check.json', 'w'), indent=1); print(json.dumps(out, indent=1))
