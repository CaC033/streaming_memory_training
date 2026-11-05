"""Training-free two-stage read: store a question-agnostic 5% of every evicted chunk (later-use selection) plus one landmark (mean key) per chunk;
at question time pick chunks by question-to-landmark attention and read only their stored tokens."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=30)
ap.add_argument('--samples', default='data/splice_test.json'); ap.add_argument('--window', type=int, default=4096); ap.add_argument('--dists', default='240,480')
ap.add_argument('--frac', type=float, default=0.05); ap.add_argument('--topk', type=int, default=3)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
W = args.window; DISTS = [int(x) for x in args.dists.split(',')]; CH = 16
PS = [int(x) for x in args.parts.split(',')]; ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
def cat_kv(parts): return [(torch.cat([p[i][0] for p in parts], 2), torch.cat([p[i][1] for p in parts], 2)) for i in range(len(FULL))]
def pick(kv, idx): return [(K[:, :, idx], V[:, :, idx]) for K, V in kv]
def ans(S, cache, mem, mp, q):
    c1 = copy.deepcopy(cache)
    if mem is not None: set_mem(c1, mem)
    return answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]   # (heads, nq, nk)
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; P = S['P']
    evc = S['ev_chunks']; ev_end_t = S['ev'][1]; ev_last = evc[-1]; asks = {}
    for d in DISTS:
        k = max(ev_last, math.ceil((ev_end_t + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); win = []; full = {}; use = {}
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], ev_chunks=evc, res={})
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]
            CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; H = CAP['H']
            win.append((k, b - a)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL:
                    qv = queries(H, li, S['pos'][:, :, a:b], n=128); tot = tot + att(qv, cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                for kk, nn_ in win:
                    if kk not in {x for x, _ in keep}:
                        o0, o1 = pos_in[kk]; full[kk] = [(cache.layers[li].keys[:, :, o0:o1].clone(), cache.layers[li].values[:, :, o0:o1].clone()) for li in FULL]
                apply_keep(cache, win, keep, P); win = keep
            for d in asks.get(k, []):
                mp = maxpos(S, k); r = rec['res'].setdefault(str(d), {})
                if not all(e in full for e in evc): r['skip'] = 1; continue
                ch = sorted(full); n_of = {c: full[c][0][0].shape[2] for c in ch}
                stored = {c: use.get(c, torch.zeros(n_of[c], device=DEV)).topk(max(1, round(args.frac * n_of[c]))).indices.sort().values for c in ch}
                skv = {c: pick(full[c], stored[c]) for c in ch}
                # question queries from the student's own context (window + state), all question tokens
                cq = copy.deepcopy(cache); CAP['on'] = True; CAP['H'] = {}; answer(S, cq, mp, q); CAP['on'] = False; HQ = CAP['H']
                QV = {}
                for li in FULL:
                    nq = HQ[li].shape[0]; QV[li] = queries(HQ, li, (mp + 1 + torch.arange(nq, device=DEV)).view(1, 1, -1).expand(3, 1, -1), n=nq)
                # stage-1 scores
                lm_score = torch.zeros(len(ch), device=DEV); ex_score = torch.zeros(len(ch), device=DEV)
                for i, li in enumerate(FULL):
                    Lk = torch.cat([full[c][i][0].float().mean(2, keepdim=True) for c in ch], 2)       # one landmark per chunk (mean key)
                    lm_score += att(QV[li], Lk).sum((0, 1))
                    Ka = torch.cat([full[c][i][0] for c in ch], 2); A = att(QV[li], Ka).sum((0, 1)); o = 0
                    for j, c in enumerate(ch): ex_score[j] += A[o:o + n_of[c]].sum(); o += n_of[c]
                top_lm = [ch[j] for j in lm_score.topk(min(args.topk, len(ch))).indices.tolist()]
                top_ex = [ch[j] for j in ex_score.topk(min(args.topk, len(ch))).indices.tolist()]
                r['stage1 evidence recall, landmark'] = len(set(top_lm) & set(evc)) / len(evc); r['stage1 evidence recall, exact'] = len(set(top_ex) & set(evc)) / len(evc)
                rb = sum(skv[c][0][0].shape[2] for c in top_lm)
                r['none'] = ans(S, cache, None, mp, q)
                r['one stage, all stored'] = ans(S, cache, cat_kv([skv[c] for c in ch]), mp, q)
                allst = cat_kv([skv[c] for c in ch]); us_all = torch.cat([use.get(c, torch.zeros(n_of[c], device=DEV))[stored[c]] for c in ch])
                r['one stage, same read budget'] = ans(S, cache, pick(allst, us_all.topk(min(rb, len(us_all))).indices.sort().values), mp, q)
                r['two stage, landmark'] = ans(S, cache, cat_kv([skv[c] for c in top_lm]), mp, q)
                r['two stage, exact scoring'] = ans(S, cache, cat_kv([skv[c] for c in top_ex]), mp, q)
                r['two stage, true evidence chunks'] = ans(S, cache, cat_kv([skv[c] for c in evc]), mp, q)
                r['two stage, landmark, all tokens of chosen chunks'] = ans(S, cache, cat_kv([full[c] for c in top_lm]), mp, q)
                r['counts'] = dict(chunks=len(ch), stored=sum(len(stored[c]) for c in ch), read_two_stage=rb)
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); torch.cuda.empty_cache()
    print(s['qid'], 'sec', rec['sec'], flush=True)
print('ALL_DONE', flush=True)
