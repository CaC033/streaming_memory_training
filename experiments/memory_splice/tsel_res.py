"""Which evicted evidence tokens should be kept as raw KV? Question-agnostic selection rules vs a question-aware upper bound."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=30)
ap.add_argument('--samples', default='data/splice_test.json'); ap.add_argument('--window', type=int, default=4096); ap.add_argument('--dists', default='240,480')
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
print('residual-rule check', flush=True)
W = args.window; DISTS = [int(x) for x in args.dists.split(',')]; CH = 16; FRAC = [0.05, 0.10]
RULES = ['random', 'later use', 'residual after 4 components', 'residual after 16 components', 'question-aware upper bound']
PS = [int(x) for x in args.parts.split(',')]; ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set()
fo = open(args.out, 'a'); L0 = FULL[0]
def kcenter(X, n):
    X = F.normalize(X.float(), dim=-1); sel = [int((X @ X.mean(0)).argmax())]; d = 1 - X @ X[sel[0]]
    for _ in range(n - 1):
        j = int(d.argmax()); sel.append(j); d = torch.minimum(d, 1 - X @ X[j])
    return torch.tensor(sel, device=DEV)
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; P = S['P']
    evc = S['ev_chunks']; ev_end_t = S['ev'][1]; ev_last = evc[-1]
    asks = {}
    for d in DISTS:
        k = max(ev_last, math.ceil((ev_end_t + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0); win = []
    evKV = {}; evH = {}; use = {}; nov = {}; recent = []   # per evidence chunk
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], ev_chunks=evc, res={})
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; cA = fwd(S, a, b, cA, [k])
            CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; H = CAP['H']
            if k in evc:
                h = F.normalize(H[L0].float(), dim=-1); evH[k] = H[L0]
                nov[k] = (1 - (h @ torch.cat(recent).T).max(1).values) if recent else torch.ones(h.shape[0], device=DEV)
            recent = (recent + [F.normalize(H[L0].float(), dim=-1)])[-5:]
            win.append((k, b - a))
            # later use: attention mass that this chunk's queries put on evidence tokens still in the window (H2O-style, question-agnostic)
            off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for e in evc:
                if e in pos_in and e != k:
                    tot = 0
                    for li in FULL:
                        qv = queries(H, li, S['pos'][:, :, a:b], n=128); Kc = cache.layers[li].keys; Vc = cache.layers[li].values
                        rep = qv.shape[1] // Kc.shape[1]; A = torch.softmax(qv.float() @ Kc.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)
                        tot = tot + A[0, :, :, pos_in[e][0]:pos_in[e][1]].sum((0, 1))
                    use[e] = use.get(e, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]
                for kk in gone:
                    if kk in evc:
                        o0, o1 = pos_in[kk]; evKV[kk] = [(cache.layers[li].keys[:, :, o0:o1].clone(), cache.layers[li].values[:, :, o0:o1].clone()) for li in FULL]
                apply_keep(cache, win, keep, P); win = keep
            for d in asks.get(k, []):
                mp = maxpos(S, k); r = rec['res'].setdefault(str(d), {})
                if not all(e in evKV for e in evc): r['skip'] = 'evidence not fully evicted'; continue
                # question-aware attention on evidence tokens under full KV (teacher)
                cq = copy.deepcopy(cA); CAP['on'] = True; CAP['H'] = {}
                lt, _ = answer(S, cq, mp, q); CAP['on'] = False; HQ = CAP['H']
                spans = [S['spans'][e] for e in evc]; qa = 0
                for li in FULL:
                    nq = HQ[li].shape[0]; qv = queries(HQ, li, (mp + 1 + torch.arange(nq, device=DEV)).view(1, 1, -1).expand(3, 1, -1), n=nq)
                    Kf = cq.layers[li].keys[:, :, :mp + 1 + nq] if False else cA.layers[li].keys
                    rep = qv.shape[1] // Kf.shape[1]; A = torch.softmax(qv.float() @ Kf.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0].sum((0, 1))
                    qa = qa + torch.cat([A[x0:x1] for x0, x1 in spans])
                Nev = int(sum(x1 - x0 for x0, x1 in spans)); qa_tot = float(qa.sum())
                scores = {'novelty': torch.cat([nov[e] for e in evc]), 'later use': torch.cat([use.get(e, torch.zeros(S['spans'][e][1] - S['spans'][e][0], device=DEV)) for e in evc]),
                          'question-aware upper bound': qa}
                Hev = torch.cat([evH[e] for e in evc])
                for rr in [4, 16]:
                    res = []
                    for e in evc:
                        h = evH[e].float(); h = h - h.mean(0); U, Sg, Vh = torch.linalg.svd(h, full_matrices=False)
                        pr = (h @ Vh[:rr].T) @ Vh[:rr]; res.append((h - pr).norm(dim=-1) / h.norm(dim=-1).clamp_min(1e-6))
                    scores[f'residual after {rr} components'] = torch.cat(res)
                def spear(x, y):
                    rx = x.argsort().argsort().float(); ry = y.argsort().argsort().float(); return float(torch.corrcoef(torch.stack([rx, ry]))[0, 1])
                r['rank correlation with question attention'] = {k: round(spear(scores[k], qa), 4) for k in ['later use', 'residual after 4 components', 'residual after 16 components']}
                r['full'] = lt.log_softmax(0).cpu().numpy().round(4).tolist()
                r['none'] = answer(S, copy.deepcopy(cache), mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
                allkv = [(torch.cat([evKV[e][i][0] for e in evc], 2), torch.cat([evKV[e][i][1] for e in evc], 2)) for i in range(len(FULL))]
                c1 = copy.deepcopy(cache); set_mem(c1, allkv); r['all'] = answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
                g = torch.Generator(device=DEV).manual_seed(0)
                for fr in FRAC:
                    n = max(1, int(round(fr * Nev)))
                    for rule in RULES:
                        if rule == 'random': idx = torch.randperm(Nev, device=DEV, generator=g)[:n]
                        elif rule == 'uniform': idx = torch.linspace(0, Nev - 1, n, device=DEV).round().long()
                        elif rule == 'coverage': idx = kcenter(Hev, n)
                        else: idx = scores[rule].topk(n).indices
                        idx = idx.sort().values
                        sel = [(K[:, :, idx], V[:, :, idx]) for K, V in allkv]
                        c1 = copy.deepcopy(cache); set_mem(c1, sel)
                        r[f'{rule} {int(fr * 100)}%'] = answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
                        r[f'{rule} {int(fr * 100)}% attention recall'] = round(float(qa[idx].sum()) / qa_tot, 4)
                r['n_evidence_tokens'] = Nev
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); torch.cuda.empty_cache()
    print(s['qid'], 'sec', rec['sec'], flush=True)
print('ALL_DONE', flush=True)
