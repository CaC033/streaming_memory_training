"""Overfit check for beacon memory: can the beacons store sample-specific content at all?
32 training samples with the largest KL(teacher || window only), 12 epochs on those same samples.
plain: KL + (1 - cos hidden) as in beacon_train.py. contrast: samples in pairs, plus hinge relu(margin + KL_own - KL_partner) for both members
(gradients through both memories), so a content-independent shift cannot lower the loss.
After every epoch, on the SAME samples: KL to teacher with own memory, partner's memory, no memory; teacher-letter agreement; attention mass of
the answer position on the memory tokens (mean over the 8 full-attention layers and heads)."""
import os, sys, json, time, math, copy, random, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='plain'); ap.add_argument('--n', type=int, default=32); ap.add_argument('--pool', type=int, default=96)
ap.add_argument('--epochs', type=int, default=12); ap.add_argument('--lam', type=float, default=1.0); ap.add_argument('--margin', type=float, default=0.2); ap.add_argument('--accum', type=int, default=4)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
from beacon_core import *
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as _rope2
OUT = f'results/beacon_overfit_{args.mode}'; os.makedirs(OUT, exist_ok=True); W = 4096
ALL = json.load(open('data/splice_train.json'))
def post_len(x):
    i = [j for j, sg in enumerate(x['segments']) if sg['role'] == 'evidence'][0]; return sum(sg['end'] - sg['start'] for sg in x['segments'][i + 1:])
ALL = [x for x in ALL if post_len(x) <= 240]; random.Random(0).shuffle(ALL); POOL = ALL[:args.pool]
def kl(ls, lt): return F.kl_div(ls.float().log_softmax(0), lt.float().log_softmax(0), log_target=True, reduction='sum')
def stream(s, Bc, grad, teacher=False):
    S = build_gpu(Bc); nC = len(S['spans']); P = S['P']; c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0) if teacher else None
    win = []; BK = {}; evicted = []
    for k in range(nC):
        a, b = S['spans'][k]
        if teacher: cA = fwd(S, a, b, cA, [k])
        cache = fwd(S, a, b, cache, [k]); S['VC'].pop(k, None)
        BK[k] = beacon_forward(cache, maxpos(S, k), grad=grad)
        win.append((k, b - a)); keep = keep_recent(win, W)
        if len(keep) < len(win):
            ks = {x for x, _ in keep}; evicted += [kk for kk, _ in win if kk not in ks]; apply_keep(cache, win, keep, P); win = keep
    for kk in [kk for kk in BK if kk not in evicted]: BK.pop(kk)
    mp = maxpos(S, nC - 1); out = dict(S=S, cache=cache, mp=mp, mem=catkv([BK[e] for e in evicted]), q=s['question'])
    if teacher:
        with torch.no_grad(): out['lt'], out['ht'] = answer(S, cA, mp, s['question'])
    return out
def mem_mass(R, mem):
    """attention mass of the answer position on the memory tokens (mean over full-attention layers and query heads)"""
    S, cache, mp = R['S'], R['cache'], R['mp']; st = snapshot(cache); n = set_mem(cache, mem); CAP['on'] = True; CAP['H'] = {}
    try:
        with torch.no_grad():
            answer(S, cache, mp, R['q']); HQ = CAP['H']; tot = []
            for li in FULL:
                attn = lm.layers[li].self_attn; h = HQ[li][-1:]; nq = HQ[li].shape[0]
                q, _ = torch.chunk(attn.q_proj(h).view(1, -1, attn.head_dim * 2), 2, dim=-1); q = attn.q_norm(q).transpose(0, 1)[None]
                pos = torch.full((3, 1, 1), mp + nq, device=DEV); cos, sin = lm.rotary_emb(h[None], pos); q, _ = _rope2(q, q, cos, sin)
                K = cache.layers[li].keys; A = att(q, K); tot.append(float(A[:, :, :n].sum(-1).mean()))
    finally:
        CAP['on'] = False
        for li in FULL:
            L = cache.layers[li]; L.keys = L.keys[:, :, n:].detach(); L.values = L.values[:, :, n:].detach()
        restore(cache, st)
    return float(np.mean(tot))
# ---- pick the n samples with the largest teacher-vs-window gap
t0 = time.time(); CPU = {}; TT = {}; gap = []
for i, s in enumerate(POOL):
    Bc = build_cpu(s); Bc['inp']['pixel_values_videos'] = Bc['inp']['pixel_values_videos'].to(torch.bfloat16); CPU[i] = Bc
    with torch.no_grad():
        R = stream(s, Bc, grad=False, teacher=True); lw, _ = ask(R['S'], R['cache'], None, R['mp'], R['q'])
    TT[i] = (R['lt'].detach(), R['ht'].detach()); gap.append((float(kl(lw, R['lt'])), i)); del R; torch.cuda.empty_cache()
sel = [i for _, i in sorted(gap, reverse=True)[:args.n]]
for i in list(CPU):
    if i not in sel: CPU.pop(i)
print('selected', len(sel), 'mean KL(teacher||window) selected %.3f vs pool %.3f' % (np.mean([g for g, i in gap if i in sel]), np.mean([g for g, _ in gap])), '%.0fs' % (time.time() - t0), flush=True)
partner = {sel[k]: sel[(k + 1) % len(sel)] for k in range(len(sel))}
opt = torch.optim.AdamW([{'params': LP, 'lr': 2e-4}, {'params': [BEMB], 'lr': 1e-3}], weight_decay=0.0)
def evaluate(ep):
    MEM = {}; rows = []
    with torch.no_grad():
        RR = {}
        for i in sel:
            RR[i] = stream(POOL[i], CPU[i], grad=False); MEM[i] = RR[i]['mem']
        for i in sel:
            R = RR[i]; lt, _ = TT[i]; ta = int(lt.argmax())
            lo, _ = ask(R['S'], R['cache'], MEM[i], R['mp'], R['q']); lp, _ = ask(R['S'], R['cache'], MEM[partner[i]], R['mp'], R['q']); lw, _ = ask(R['S'], R['cache'], None, R['mp'], R['q'])
            rows.append(dict(kl_own=float(kl(lo, lt)), kl_partner=float(kl(lp, lt)), kl_window=float(kl(lw, lt)), agree_own=int(lo.argmax()) == ta, agree_partner=int(lp.argmax()) == ta,
                             agree_window=int(lw.argmax()) == ta, same_answer_own_partner=int(lo.argmax()) == int(lp.argmax()), mass_own=mem_mass(R, MEM[i])))
        del RR
    m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}; m['epoch'] = ep
    print('  eval epoch %d: KL own %.3f partner %.3f window %.3f | teacher agreement own %.3f partner %.3f window %.3f | same answer own/partner %.3f | memory attention mass %.4f'
          % (ep, m['kl_own'], m['kl_partner'], m['kl_window'], m['agree_own'], m['agree_partner'], m['agree_window'], m['same_answer_own_partner'], m['mass_own']), flush=True)
    json.dump(m, open(f'{OUT}/eval_ep{ep}.json', 'w')); torch.cuda.empty_cache(); return m
hist = [evaluate(0)]; step = 0
for ep in range(1, args.epochs + 1):
    order = sel[:]; random.Random(ep).shuffle(order); tl = []
    if args.mode == 'plain':
        for i in order:
            R = stream(POOL[i], CPU[i], grad=True); lt, ht = TT[i]; ls, hs = ask(R['S'], R['cache'], R['mem'], R['mp'], R['q'], grad=True)
            loss = kl(ls, lt) + (1 - F.cosine_similarity(hs.float(), ht.float(), dim=0)); (loss / args.accum).backward(); tl.append(float(loss)); step += 1
            if step % args.accum == 0: torch.nn.utils.clip_grad_norm_(LP + [BEMB], 1.0); opt.step(); opt.zero_grad()
            del R, ls, hs, loss; torch.cuda.empty_cache()
    else:
        for a_, b_ in zip(order[0::2], order[1::2]):
            Ra = stream(POOL[a_], CPU[a_], grad=True); Rb = stream(POOL[b_], CPU[b_], grad=True); loss = 0
            for X, Y, i in [(Ra, Rb, a_), (Rb, Ra, b_)]:
                lt, ht = TT[i]; lo, ho = ask(X['S'], X['cache'], X['mem'], X['mp'], X['q'], grad=True); lp, _ = ask(X['S'], X['cache'], Y['mem'], X['mp'], X['q'], grad=True)
                ko, kp = kl(lo, lt), kl(lp, lt); loss = loss + ko + (1 - F.cosine_similarity(ho.float(), ht.float(), dim=0)) + args.lam * F.relu(args.margin + ko - kp)
            (loss / args.accum).backward(); tl.append(float(loss) / 2); step += 2
            if step % args.accum == 0: torch.nn.utils.clip_grad_norm_(LP + [BEMB], 1.0); opt.step(); opt.zero_grad()
            del Ra, Rb, loss; torch.cuda.empty_cache()
    print(f'epoch {ep} train loss {np.mean(tl):.4f} {time.time() - t0:.0f}s', flush=True); hist.append(evaluate(ep))
json.dump(hist, open(f'{OUT}/history.json', 'w')); print('ALL_DONE', flush=True)
