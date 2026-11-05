"""Detail store made only of in-distribution tokens (interrupted splices, clean test). One base-model stream with the 4096-token window; EVERY evicted
token's KV (8 full-attention layers) is kept, with its later-use score (attention it received from later chunks while in the window), chunk id,
online segment id (new segment when 1 - cos of consecutive chunk mean states at the layer-23 input > 0.08) and its own layer-23 input state.
At each ask the question is answered with window + one of these detail stores (prepended, own RoPE positions):
  full: all evicted tokens exact (reference) | window only
  representatives: tokens grouped greedily (most-used first becomes the representative; members = remaining tokens of the same scope with
    cosine > threshold); the representative is a REAL token repeated (count) times == log(count) added to its attention score.
  budgeted (B distinct tokens): exact B most-used | equal share per segment (most-used tokens of each segment, every other token of the segment
    counted with its nearest kept token) | most-used groups at a threshold (group use = sum of member use), kept with counts or counted once.
Metrics: answer letter log-probs; at question time (last 8 question tokens of the full-reference run) per-layer attention-output error vs the
full reference and the attention share landing on the detail store."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
import torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=5)
ap.add_argument('--n', type=int, default=300); ap.add_argument('--samples', default='data/interrupt_test.json')
args = ap.parse_args(); sys.argv = [sys.argv[0]]; os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc4 import *
from memc4 import _att
W = 4096; CH = 16; DISTS = [120, 240, 480]; LF = 23; DELTA = 0.08
BUDGETS = [128, 256, 512, 1024]; TAUS_ALL = [0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5]; TAUS_B = [0.9, 0.8, 0.7]

def groups(X, use, scope_ids, tau):
    """greedy grouping inside each scope; returns (rep index, count, member->rep) over the N tokens"""
    N = X.shape[0]; rep_of = torch.empty(N, dtype=torch.long, device=DEV)
    for sid in scope_ids.unique().tolist():
        idx = (scope_ids == sid).nonzero().squeeze(1); o = idx[use[idx].argsort(descending=True)]; Xo = X[o]
        S = (Xo @ Xo.T) > tau; un = torch.ones(len(o), dtype=torch.bool, device=DEV); free = un.clone()
        lead = torch.full((len(o),), -1, dtype=torch.long, device=DEV)
        S_cpu = None
        while True:
            nz = free.nonzero()
            if len(nz) == 0: break
            i = int(nz[0]); mem = free & S[i]; mem[i] = True; lead[mem] = i; free &= ~mem
        rep_of[o] = o[lead]
    reps, cnt = rep_of.unique(return_counts=True)
    return reps, cnt, rep_of

def kv_of(EK, EV, idx):
    return [(k[:, :, idx], v[:, :, idx]) for k, v in zip(EK, EV)]

ALL = json.load(open(args.samples))[:args.n]; samples = [x for i, x in enumerate(ALL) if i % args.nparts == args.part]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a')
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; seed_of(s['qid']); P = S['P']; EVC = set(all_ev_chunks(s))
    asks = {}
    for d in DISTS:
        k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], res={}, info={})
    EKl = [[] for _ in FULL]; EVl = [[] for _ in FULL]; Ul, Fl, Cl, Gl = [], [], [], []; seg = -1; prevf = None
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
                gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]
                for kk in gone:
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); Hk = Hs.pop(kk)
                    for i, li in enumerate(FULL): EKl[i].append(cache.layers[li].keys[:, :, o0:o1].clone()); EVl[i].append(cache.layers[li].values[:, :, o0:o1].clone())
                    f = Hk[LF].float().mean(0)
                    if prevf is None or 1 - float(F.cosine_similarity(prevf, f, dim=0)) > DELTA: seg += 1
                    prevf = f
                    Ul.append(u.float()); Fl.append(F.normalize(Hk[LF].float(), dim=-1).half()); Cl.append(torch.full((o1 - o0,), kk, device=DEV)); Gl.append(torch.full((o1 - o0,), seg, device=DEV))
                apply_keep(cache, win, keep, P); win = keep
            for d in asks.get(k, []):
                if not Ul: continue
                mp = maxpos(S, k); EK = [torch.cat(x, 2) for x in EKl]; EV = [torch.cat(x, 2) for x in EVl]
                Uu = torch.cat(Ul); X = torch.cat(Fl); Ch = torch.cat(Cl); Sg = torch.cat(Gl); N = len(Uu)
                full = kv_of(EK, EV, torch.arange(N, device=DEV))
                # question queries from the full-reference run
                c1 = copy.deepcopy(cache); set_mem(c1, full); CAP['on'] = True; CAP['H'] = {}; lg_full = answer(S, c1, mp, q)[0]; CAP['on'] = False; QH = CAP['H']; del c1
                sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + S['post'], add_special_tokens=False), device=DEV)
                pp = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1); QQ = []
                for li in FULL:
                    attn = lm.layers[li].self_attn; hq = QH[li][-8:]
                    qq, _ = torch.chunk(attn.q_proj(hq).view(8, -1, attn.head_dim * 2), 2, dim=-1); qq = attn.q_norm(qq).transpose(0, 1)[None]
                    cs, sn = lm.rotary_emb(hq[None], pp[:, :, -8:]); qq, _ = apply_rotary_pos_emb(qq, qq, cs, sn); QQ.append(qq[0].float())
                def readout(kv):
                    out = []
                    for i, li in enumerate(FULL):
                        Kw, Vw = cache.layers[li].keys[0].float(), cache.layers[li].values[0].float()
                        Kd, Vd = (kv[i][0][0].float(), kv[i][1][0].float()) if kv is not None else (Kw[:, :0], Vw[:, :0])
                        Kt = torch.cat([Kd, Kw], 1); Vt = torch.cat([Vd, Vw], 1); rep = QQ[i].shape[0] // Kt.shape[0]
                        p = torch.softmax(QQ[i] @ Kt.repeat_interleave(rep, 0).transpose(-1, -2) / math.sqrt(QQ[i].shape[-1]), -1); o = p @ Vt.repeat_interleave(rep, 0)
                        out.append((o, float(p[:, :, :Kd.shape[1]].sum(-1).mean())))
                    return out
                ref = readout(full)
                r = rec['res'].setdefault(str(d), {}); info = rec['info'].setdefault(str(d), {})
                def ev(name, idx, stored):
                    kv = None if idx is None else kv_of(EK, EV, idx)
                    if kv is None: lgp = None
                    c2 = copy.deepcopy(cache); set_mem(c2, kv); lg = answer(S, c2, mp, q)[0]; del c2
                    ro = readout(kv); err = float(np.mean([float((((o - o0) ** 2).sum(-1) / ((o0 ** 2).sum(-1) + 1e-8)).mean()) for (o, _), (o0, _) in zip(ro, ref)]))
                    r[name] = dict(lp=lg.log_softmax(0).cpu().numpy().round(4).tolist(), err=round(err, 5), mass=round(float(np.mean([m_ for _, m_ in ro])), 5),
                                   stored=int(stored), attended=0 if idx is None else int(len(idx)))
                r['full'] = dict(lp=lg_full.log_softmax(0).cpu().numpy().round(4).tolist(), err=0.0, mass=round(float(np.mean([m_ for _, m_ in ref])), 5), stored=N, attended=N)
                ev('window only', None, 0)
                G = {}
                for tau in sorted(set(TAUS_ALL) | set(TAUS_B)): G[('seg', tau)] = groups(X, Uu, Sg, tau)
                for tau in TAUS_ALL:
                    reps, cnt, _ = G[('seg', tau)]; ev(f'all evicted as representatives, similarity {tau}', reps.repeat_interleave(cnt), len(reps))
                reps, cnt, rep_of = G[('seg', 0.8)]; ev('all evicted as representatives, similarity 0.8, each counted once', reps, len(reps))
                # representative = most recent member instead of most used
                last = torch.full((N,), -1, dtype=torch.long, device=DEV); last.scatter_reduce_(0, rep_of, torch.arange(N, device=DEV), reduce='amax', include_self=True)
                ev('all evicted as representatives, similarity 0.8, most recent member as representative', last[reps].repeat_interleave(cnt), len(reps))
                for B in BUDGETS:
                    if B >= N: continue
                    top = Uu.topk(B).indices; ev(f'{B}: exact most-used', top, B)
                    # equal share per segment
                    segs = Sg.unique(); share = max(1, B // len(segs)); keep_i = []
                    for g in segs.tolist():
                        idx = (Sg == g).nonzero().squeeze(1); keep_i.append(idx[Uu[idx].topk(min(share, len(idx))).indices])
                    keep_i = torch.cat(keep_i)
                    if len(keep_i) > B: keep_i = keep_i[Uu[keep_i].topk(B).indices]
                    kept_seg = Sg[keep_i]; cnt_e = torch.zeros(len(keep_i), dtype=torch.long, device=DEV)
                    for g in kept_seg.unique().tolist():
                        mi = (kept_seg == g).nonzero().squeeze(1); idx = (Sg == g).nonzero().squeeze(1)
                        nn_ = (X[idx] @ X[keep_i[mi]].T).argmax(1); cnt_e[mi] += torch.bincount(nn_, minlength=len(mi))
                    cnt_e = cnt_e.clamp_min(1); ev(f'{B}: equal share per segment, counted', keep_i.repeat_interleave(cnt_e), len(keep_i))
                    for tau in TAUS_B:
                        reps, cnt, rep_of = G[('seg', tau)]; gm = torch.zeros(N, device=DEV).index_add_(0, rep_of, Uu)[reps]
                        sel = gm.topk(min(B, len(reps))).indices; ev(f'{B}: most-used groups, similarity {tau}, counted', reps[sel].repeat_interleave(cnt[sel]), len(sel))
                        if tau == 0.8: ev(f'{B}: most-used groups, similarity 0.8, counted once', reps[sel], len(sel))
                    if B == 512:
                        for scope, sc_ids in [('chunk', Ch), ('whole stream', torch.zeros_like(Sg))]:
                            reps, cnt, rep_of = groups(X, Uu, sc_ids, 0.8); gm = torch.zeros(N, device=DEV).index_add_(0, rep_of, Uu)[reps]
                            sel = gm.topk(min(B, len(reps))).indices; ev(f'512: most-used groups, similarity 0.8, counted, grouped within {scope}', reps[sel].repeat_interleave(cnt[sel]), len(sel))
                info.update(N=N, segments=int(Sg.max() - Sg.min() + 1), ev_tokens=int(sum(int((Ch == c_).sum()) for c_ in EVC)),
                            groups={str(t): int(len(G[('seg', t)][0])) for t in TAUS_ALL})
                del EK, EV, full, G; torch.cuda.empty_cache()
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); print(s['qid'], rec['sec'], {d: v.get('N') for d, v in rec['info'].items()}, flush=True)
    del cache, S, EKl, EVl, Ul, Fl, Cl, Gl; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
