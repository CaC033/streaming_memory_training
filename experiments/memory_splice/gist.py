"""Training-free check: does the LLM's own window-level representation (KV of a short summary prompt appended after each 16 s chunk)
carry more of the chunk than the same number of raw visual tokens?"""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=30)
ap.add_argument('--samples', default='data/splice_test.json'); ap.add_argument('--window', type=int, default=4096); ap.add_argument('--dists', default='240,480')
ap.add_argument('--prompt', default=' In summary, this part of the video shows')
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
W = args.window; DISTS = [int(x) for x in args.dists.split(',')]; CH = 16
PID = torch.tensor(proc.tokenizer.encode(args.prompt, add_special_tokens=False), device=DEV); NP = len(PID)
print('prompt tokens', NP, flush=True)
PS = [int(x) for x in args.parts.split(',')]; ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
@torch.no_grad()
def fwd_pos(S, a, b, cache, ks, shift):
    ids = S['ids'][a:b]; e = model.get_input_embeddings()(ids[None]); m = ids == VTOK
    if m.any(): e[0, m] = torch.cat([vis(S, k) for k in ks], 0)
    return lm(inputs_embeds=e, position_ids=S['pos'][:, :, a:b] + shift, past_key_values=cache, use_cache=True).past_key_values
@torch.no_grad()
def fwd_prompt(cache, start):
    e = model.get_input_embeddings()(PID[None]); p = (start + torch.arange(NP, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    return lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True).past_key_values
def kvslice(cache, o0, o1): return [(cache.layers[li].keys[:, :, o0:o1].clone(), cache.layers[li].values[:, :, o0:o1].clone()) for li in FULL]
def cat_kv(parts): return [(torch.cat([p[i][0] for p in parts], 2), torch.cat([p[i][1] for p in parts], 2)) for i in range(len(FULL))]
def pick(kv, idx): return [(K[:, :, idx], V[:, :, idx]) for K, V in kv]
def ans(S, cache, mem, mp, q):
    c1 = copy.deepcopy(cache)
    if mem is not None: set_mem(c1, mem)
    return answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; P = S['P']
    evc = S['ev_chunks']; ev_end_t = S['ev'][1]; ev_last = evc[-1]; asks = {}
    for d in DISTS:
        k = max(ev_last, math.ceil((ev_end_t + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0); win = []
    store = {}; use = {}; rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], ev_chunks=evc, n_prompt=NP, res={})
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; shift = NP * k; mpk = maxpos(S, k) + shift
            cA = fwd_prompt(fwd_pos(S, a, b, cA, [k], shift), mpk + 1)
            CAP['on'] = True; CAP['H'] = {}; cache = fwd_pos(S, a, b, cache, [k], shift); CAP['on'] = False; H = CAP['H']
            cache = fwd_prompt(cache, mpk + 1)
            win.append((k, b - a + NP))
            off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:                     # later-use: attention from this chunk's queries onto earlier chunks' visual tokens
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL:
                    qv = queries(H, li, S['pos'][:, :, a:b] + shift, n=128); Kc = cache.layers[li].keys
                    rep = qv.shape[1] // Kc.shape[1]; A = torch.softmax(qv.float() @ Kc.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)
                    tot = tot + A[0, :, :, o0:o1 - NP].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                for kk, nn_ in win:
                    if kk not in {x for x, _ in keep}:
                        o0, o1 = pos_in[kk]; store[kk] = dict(vis=kvslice(cache, o0, o1 - NP), gist=kvslice(cache, o1 - NP, o1))
                apply_keep(cache, win, keep, P); win = keep
            for d in asks.get(k, []):
                mp = mpk + NP; r = rec['res'].setdefault(str(d), {})
                if not all(e in store for e in evc): r['skip'] = 'evidence not fully evicted'; continue
                g = torch.Generator(device=DEV).manual_seed(0)
                r['full'] = ans(S, cA, None, mp, q); r['none'] = ans(S, cache, None, mp, q)
                ev_vis = cat_kv([store[e]['vis'] for e in evc]); ev_gist = cat_kv([store[e]['gist'] for e in evc]); nev = ev_vis[0][0].shape[2]; ng = ev_gist[0][0].shape[2]
                r['all evidence tokens'] = ans(S, cache, cat_kv([store[e]['vis'] for e in evc] + [store[e]['gist'] for e in evc]), mp, q)
                r['evidence summary tokens'] = ans(S, cache, ev_gist, mp, q)
                r['evidence random visual, same count'] = ans(S, cache, pick(ev_vis, torch.randperm(nev, device=DEV, generator=g)[:ng].sort().values), mp, q)
                r['evidence random visual 5%'] = ans(S, cache, pick(ev_vis, torch.randperm(nev, device=DEV, generator=g)[:max(1, round(0.05 * nev))].sort().values), mp, q)
                ev_ks = sorted(store); a_vis = cat_kv([store[e]['vis'] for e in ev_ks]); a_gist = cat_kv([store[e]['gist'] for e in ev_ks]); na = a_vis[0][0].shape[2]; nga = a_gist[0][0].shape[2]
                r['all evicted summary tokens'] = ans(S, cache, a_gist, mp, q)
                r['all evicted random visual, same count'] = ans(S, cache, pick(a_vis, torch.randperm(na, device=DEV, generator=g)[:nga].sort().values), mp, q)
                us = torch.cat([use.get(e, torch.zeros(store[e]['vis'][0][0].shape[2], device=DEV)) for e in ev_ks])
                r['all evicted later-use visual, same count'] = ans(S, cache, pick(a_vis, us.topk(nga).indices.sort().values), mp, q)
                r['counts'] = dict(evidence_visual=nev, evidence_summary=ng, evicted_visual=na, evicted_summary=nga, evicted_chunks=len(ev_ks))
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); torch.cuda.empty_cache()
    print(s['qid'], 'sec', rec['sec'], flush=True)
print('ALL_DONE', flush=True)
