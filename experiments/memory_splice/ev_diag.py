"""Where does the gap between raw details and full KV come from? Base model, no memory, interrupted splices.
At each ask: full KV, window only, raw 512 / 1024 (later-use, balanced by chunk), and oracle variants that know which chunks are evidence:
raw 512 drawn only from evidence chunks, all evidence-chunk tokens, raw 512 + all evidence. Records how many stored raw tokens come from evidence."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--samples', default='data/interrupt_test.json'); ap.add_argument('--out'); ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=5)
ap.add_argument('--dists', default='120,240,480'); ap.add_argument('--limit', type=int, default=0); args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc4 import *
from memc4 import _att
W = 4096; CH = 16; DISTS = [int(x) for x in args.dists.split(',')]
PS = [int(x) for x in args.parts.split(',')]; ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
if args.limit: samples = samples[:args.limit]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a')
def ncount(st, ev): return 0 if st.K is None else int(sum(int(u) in ev for u in st.u.tolist()))
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; seed_of(s['qid']); P = S['P']; EV = set(S['ev_chunks'])
    asks = {}
    for d in DISTS:
        k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], ev_chunks=S['ev_chunks'], res={})
    st = dict(r512=RawStore(512, 'chunk'), r1024=RawStore(1024, 'chunk'), ev512=RawStore(512, 'chunk'), evall=RawStore(10 ** 9, 'chunk'))
    with torch.no_grad():
        c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0); win = []; use = {}
        for k in range(nC):
            a_, b_ = S['spans'][k]; cA = fwd(S, a_, b_, cA, [k])
            CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; H = CAP['H']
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
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); tp = u.topk(max(1, round(0.10 * (o1 - o0)))); idx = tp.indices + o0
                    Kr = [cache.layers[li].keys[:, :, idx].clone() for li in FULL]; Vr = [cache.layers[li].values[:, :, idx].clone() for li in FULL]
                    st['r512'].add(Kr, Vr, tp.values, kk); st['r1024'].add(Kr, Vr, tp.values, kk)
                    if kk in EV:
                        st['ev512'].add(Kr, Vr, tp.values, kk); ia = torch.arange(o0, o1, device=DEV)
                        st['evall'].add([cache.layers[li].keys[:, :, ia].clone() for li in FULL], [cache.layers[li].values[:, :, ia].clone() for li in FULL], u, kk)
                apply_keep(cache, win, keep, P); win = keep
            for d in asks.get(k, []):
                mp = maxpos(S, k); r = rec['res'].setdefault(str(d), {})
                def L(m_, base=cache):
                    c1 = copy.deepcopy(base); set_mem(c1, m_); return answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
                inwin = {kk for kk, _ in win}
                r['full KV'] = L(None, cA); r['window only'] = L(None)
                r['raw 512'] = L(st['r512'].kv()); r['raw 1024'] = L(st['r1024'].kv())
                r['raw 512 from evidence chunks only'] = L(st['ev512'].kv()); r['all evidence tokens'] = L(st['evall'].kv())
                r['raw 512 + all evidence tokens'] = L(catkv([st['r512'].kv(), st['evall'].kv()]))
                r['n'] = dict(ev_in_window=len(EV & inwin), ev_total=len(EV), ev_tokens_in_raw512=ncount(st['r512'], EV), ev_tokens_in_raw1024=ncount(st['r1024'], EV),
                              all_ev_tokens=0 if st['evall'].K is None else int(st['evall'].K[0].shape[2]))
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); print(s['qid'], rec['sec'], flush=True)
    del cache, cA, S, st; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
