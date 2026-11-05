"""How well does 'merge vs new' group chunks by their true source video? No QA, routing only.
For each interrupted-splice stream: run the writer (route/K as given), track which item every evicted chunk ends up in (following pair merges),
and at each ask time report (a) whether the two evidence visits share an item, (b) ARI between item assignment and source video over evicted chunks."""
import os, sys, json, time, math, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--samples', default='data/interrupt_test.json'); ap.add_argument('--out'); ap.add_argument('--ckpt'); ap.add_argument('--route'); ap.add_argument('--merge', default='exact')
ap.add_argument('--K', type=int, default=4); ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=3); ap.add_argument('--dists', default='120,240,480')
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc4 import *
from sklearn.metrics import adjusted_rand_score as ARI
st = torch.load(args.ckpt, map_location='cpu', weights_only=False); a = st.get('args', {})
writer = Writer4(m=a.get('m', 16), K=args.K, route=args.route, merge=args.merge, span=a.get('span', 2)).to(DEV)
print('load', writer.load_state_dict(st['writer'], strict=False), args.route, 'K', args.K, flush=True); writer.eval()
W = 4096; CH = 16; DISTS = [int(x) for x in args.dists.split(',')]
PS = [int(x) for x in args.parts.split(',')]; ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a')
def chunk_sources(s):
    T0, lab = 0, []
    for j, seg in enumerate(s['segments']):
        n = len(np.arange(seg['start'] + 0.5, seg['end'], 1.0))
        if n == 0: continue
        lab += [(seg['video'], seg['role'], j)] * n; T0 += n
    out = []
    for k in range((T0 + CH - 1) // CH):
        fr = lab[k * CH:(k + 1) * CH]; vids = [f[0] for f in fr]; out.append(max(set(vids), key=vids.count))
    return out, lab
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); P = S['P']; seed_of(s['qid'])
    src, lab = chunk_sources(s); evv = [g['video'] for g in s['segments'] if g['role'] == 'evidence'][0]
    ev_idx = [j for j, g in enumerate(s['segments']) if g['role'] == 'evidence']
    visit = {}
    for k in range(nC):
        fr = lab[k * CH:(k + 1) * CH]
        for v_i, j in enumerate(ev_idx):
            if any(f[2] == j for f in fr): visit.setdefault(v_i, []).append(k)
    asks = {}
    for d in DISTS:
        k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    rec = dict(qid=s['qid'], visits=visit, res={}); owner = {}
    with torch.no_grad():
        cache = fwd(S, 0, P, None); bank = dict(items=[]); win = []; Hs = {}; mem = None
        for k in range(nC):
            a_, b_ = S['spans'][k]
            n = set_mem(cache, detach_mem(mem)); CAP['on'] = True; CAP['H'] = {}
            cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; strip_mem(cache, n); Hs[k] = CAP['H']
            win.append((k, b_ - a_)); keep = keep_recent(win, W)
            if len(keep) < len(win):
                gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]; apply_keep(cache, win, keep, P); win = keep
                for kk in gone:
                    uid = writer.write(bank, Hs.pop(kk), maxpos(S, kk), k)
                    for x, y in bank.pop('relabel', []):
                        for c_ in owner:
                            if owner[c_] == x: owner[c_] = y
                    owner[kk] = uid
                mem = writer.kv(bank)
            for d in asks.get(k, []):
                ev = sorted(owner); y_true = [src[c_] for c_ in ev]; y_pred = [owner[c_] for c_ in ev]
                v0 = [owner[c_] for c_ in visit.get(0, []) if c_ in owner]; v1 = [owner[c_] for c_ in visit.get(1, []) if c_ in owner]
                same = None if not v0 or not v1 else float(len(set(v0) & set(v1)) > 0)
                evset = set(v0 + v1); pure = None
                if evset:
                    mem_ch = [c_ for c_ in ev if owner[c_] in evset]; pure = float(np.mean([src[c_] == evv for c_ in mem_ch]))
                rec['res'][str(d)] = dict(n_evicted=len(ev), items=len(bank['items']), ari=float(ARI(y_true, y_pred)) if len(ev) > 1 else None,
                                          visits_share_item=same, ev_item_purity=pure, n_videos=len(set(y_true)))
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); print(s['qid'], rec['sec'], flush=True)
    del cache, S; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
