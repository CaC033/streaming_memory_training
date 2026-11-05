"""Beacon memory evaluation on NExT-QA splice test (questions 240/480 s after evidence end, 4K window, evidence fully evicted)."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=10); ap.add_argument('--ckpt', default='results/beacon/final.pt')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
from beacon_core import *
os.makedirs(os.path.dirname(args.out), exist_ok=True); W = 4096; CH = 16
ck = torch.load(args.ckpt, weights_only=False); load_lora(ck['lora']); BEMB.data.copy_(ck['bemb'].to(DEV))
PS = [int(x) for x in args.parts.replace(':', ',').split(',')]; ALL = json.load(open('data/splice_test.json')); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a'); prev = None; last_bt = None
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); P = S['P']; q = s['question']; evc = S['ev_chunks']; asks = {}
    for d in [240, 480]:
        k = max(evc[-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0); win = []; use = {}; BT, BU, RAW = {}, {}, {}; evicted = []
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], ev_chunks=evc, res={})
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; cA = fwd(S, a, b, cA, [k])
            CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
            BT[k] = beacon_forward(cache, maxpos(S, k), trained=True); BU[k] = beacon_forward(cache, maxpos(S, k), trained=False)
            win.append((k, b - a)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + att(queries(H, li, S['pos'][:, :, a:b], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                for kk, nn_ in win:
                    if kk in {x for x, _ in keep}: continue
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); order = u.argsort(descending=True)
                    RAW[kk] = dict(kv=[(cache.layers[li].keys[:, :, o0:o1].clone(), cache.layers[li].values[:, :, o0:o1].clone()) for li in FULL], order=order); evicted.append(kk)
                apply_keep(cache, win, keep, P); win = keep
            for d in asks.get(k, []):
                mp = maxpos(S, k); r = rec['res'].setdefault(str(d), {})
                if not all(e in RAW for e in evc): r['skip'] = 'evidence not fully evicted'; continue
                ev_ = sorted(RAW)
                def rawsel(n_per=None, frac=None):
                    out = []
                    for e in ev_:
                        n = RAW[e]['kv'][0][0].shape[2]; m = n_per if n_per else max(1, round(frac * n)); idx = RAW[e]['order'][:m].sort().values
                        out.append([(K[:, :, idx], V[:, :, idx]) for K, V in RAW[e]['kv']])
                    return catkv(out)
                bt = catkv([BT[e] for e in ev_]); bu = catkv([BU[e] for e in ev_]); r5 = rawsel(frac=0.05); rs = rawsel(n_per=MB)
                L = lambda c, m: ask(S, c, m, mp, q)[0].float().log_softmax(0).cpu().numpy().round(4).tolist()
                r['full KV'] = L(cA, None); r['window only'] = L(cache, None)
                r['beacons, trained'] = L(cache, bt); r['beacons, untrained (summary-prompt init)'] = L(cache, bu)
                if prev is not None: r['beacons of another sample'] = L(cache, prev)
                r['raw later-use, same count as beacons'] = L(cache, rs); r['raw later-use 5%'] = L(cache, r5); r['raw later-use 5% + beacons'] = L(cache, catkv([r5, bt]))
                r['counts'] = dict(chunks=len(ev_), beacons=int(bt[0][0].shape[2]), raw5=int(r5[0][0].shape[2]))
                last_bt = bt
    if last_bt is not None: prev = last_bt
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); print(s['qid'], rec['sec'], flush=True)
    del cache, cA, BT, BU, RAW, S; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
