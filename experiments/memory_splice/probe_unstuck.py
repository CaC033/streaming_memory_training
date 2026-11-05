"""Zero-GPU probes for the review: (1) weight change between checkpoints; (2) routing activity logged during training; (3) leakage of held-out /
test streams into training subsets (by qid and by evidence source video)."""
import json, random, torch, numpy as np
def sd(p): return torch.load(p, map_location='cpu', weights_only=False)
C = {n: sd(f'runs/{n}/ckpt.pt') for n in ['c6_time', 'c8_time8', 'c8_bound8', 'c8_time8L', 'c8_bound8L', 'c8_time16', 'c8_bound16']}
base = C['c6_time']['writer']
print('== (1) relative weight change vs c6_time (Frobenius) and scalar gates')
for n, s in C.items():
    w = s['writer']; ch = {k: float((w[k].float() - base[k].float()).norm() / (base[k].float().norm() + 1e-8)) for k in base if k in w and w[k].shape == base[k].shape and w[k].dtype.is_floating_point}
    top = sorted(ch.items(), key=lambda x: -x[1])[:4]
    print(f'   {n:12s} step {s.get("step")} route {s.get("args", {}).get("route")} K {s.get("args", {}).get("K")} n_train {s.get("args", {}).get("n_train")} | largest changes ' + ', '.join(f'{k} {v:.3f}' for k, v in top),
          '| kgate', None if 'kgate' not in w else round(float(w['kgate'].float().mean()), 3), 'vgate', round(float(w['vgate'].float().mean()), 3))
print('== (2) routing activity in training history (mean per sample over the last 200 samples)')
for n, s in C.items():
    h = [x for x in s.get('hist', []) if 'items' in x][-200:]
    if h: print(f'   {n:12s} items {np.mean([x["items"] for x in h]):.2f} merge-into {np.mean([x["merge"] for x in h]):.2f} new {np.mean([x["new"] for x in h]):.2f} pair-merge {np.mean([x["pair"] for x in h]):.2f} raw tokens {np.mean([x.get("nraw", 0) for x in h]):.0f}')
print('== (3) leakage checks')
TR = json.load(open('data/interrupt_train.json')); TE = json.load(open('data/interrupt_test.json')); HO = json.load(open('data/interrupt_heldout.json'))
SM = [s for s in TR if s.get('post', 0) <= 240]; random.Random(0).shuffle(SM); used = SM[:1200]
ev = lambda s: {g['video'] for g in s['segments'] if g['role'] == 'evidence'}
allv = lambda s: {g['video'] for g in s['segments']}
uq = {s['qid'] for s in used}; uev = set().union(*[ev(s) for s in used]); uall = set().union(*[allv(s) for s in used])
for nm, X in [('held-out', HO), ('test', TE)]:
    q_overlap = sum(s['qid'] in uq for s in X); ev_in_ev = np.mean([len(ev(s) & uev) > 0 for s in X]); ev_in_any = np.mean([len(ev(s) & uall) > 0 for s in X])
    same_q = np.mean([any(u['qid'].split('_')[0] == s['qid'].split('_')[0] for u in used if ev(u) & ev(s)) for s in X[:200]])
    print(f'   {nm}: streams {len(X)} | qid overlap with training {q_overlap} | evidence video was an evidence video in training {ev_in_ev:.3f} | evidence video appeared anywhere in training streams {ev_in_any:.3f}')
TRv = set().union(*[allv(s) for s in TR]); TEv = set().union(*[allv(s) for s in TE])
print(f'   source videos: train streams {len(TRv)}, test streams {len(TEv)}, shared {len(TRv & TEv)}')
