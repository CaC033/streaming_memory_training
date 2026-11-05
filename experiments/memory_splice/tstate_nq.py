"""NExT-QA splice test: does the trained DeltaNet state add to a raw 5% detail store? (4K window, questions 240/480 s after evidence end)"""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=10)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
from tstate_core import *
os.makedirs(os.path.dirname(args.out), exist_ok=True); W = 4096; CH = 16
PS = [int(x) for x in args.parts.replace(':', ',').split(',')]; ALL = json.load(open('data/splice_test.json')); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a')
def run(S, mode, asks, evc, q, res, teacher):
    set_mode(mode); P = S['P']; nC = len(S['spans']); c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0) if teacher else None
    win = []; use = {}; RAW = {}
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]
            if teacher: cA = fwd(S, a, b, cA, [k])
            CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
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
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); m = max(1, round(0.05 * (o1 - o0)))
                    idx = u.topk(m).indices.sort().values + o0; RAW[kk] = [(cache.layers[li].keys[:, :, idx].clone(), cache.layers[li].values[:, :, idx].clone()) for li in FULL]
                apply_keep(cache, win, keep, P); win = keep
            for d in asks.get(k, []):
                r = res.setdefault(str(d), {})
                if not all(e in RAW for e in evc): r['skip'] = 1; continue
                mp = maxpos(S, k); raw5 = catkv([RAW[e] for e in sorted(RAW)]); cc = cleared_cache(S, win)
                nm = 'base model' if mode == 'base' else 'trained state'
                if teacher: r['base model, full KV'] = ask(S, cA, None, mp, q)
                r[f'{nm}, window only'] = ask(S, cache, None, mp, q); r[f'{nm}, state cleared'] = ask(S, cc, None, mp, q)
                r[f'{nm}, window + raw 5%'] = ask(S, cache, raw5, mp, q); r[f'{nm}, state cleared + raw 5%'] = ask(S, cc, raw5, mp, q)
                r['n_raw5'] = int(raw5[0][0].shape[2]); del cc
    del cache, cA
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); evc = S['ev_chunks']; asks = {}
    for d in [240, 480]:
        k = max(evc[-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    res = {}
    run(S, 'base', asks, evc, s['question'], res, teacher=True); run(S, 'trained', asks, evc, s['question'], res, teacher=False)
    fo.write(json.dumps(dict(qid=s['qid'], type=s['type'], answer=s['answer'], ev_chunks=evc, res=res, sec=round(time.time() - t0, 1))) + '\n'); fo.flush()
    print(s['qid'], round(time.time() - t0, 1), flush=True); del S; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
