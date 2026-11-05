import json, glob, numpy as np, collections
rng = np.random.default_rng(0); L = 'ABCD'; R = {}
for f in glob.glob('results/lvb_reenc/p*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'q': R[r['uid']] = r
F = {}
for f in glob.glob('results/lvb_route3/p*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'q': F[r['uid']] = r
E = {}
for f in glob.glob('results/lvb_evonly/p*.jsonl'):
    for l in open(f): r = json.loads(l); E[r['uid']] = r
for u, r in R.items():
    if u in F: r['res']['full KV (other run)'] = F[u]['res']['full KV']
    if u in E: r['res']['evidence-only clip with margin (other run)'] = E[u]['res']['evidence only, 1 fps, 320x240']
Q = list(R.values()); print('questions', len(Q), 'videos', len({r['video'] for r in Q}))
ok = lambda r, c: float(int(np.argmax(r['res'][c])) == L.index(r['answer']))
C = list(Q[0]['res']) if Q else []
for r in Q:
    for c in r['res']:
        if c not in C: C.append(c)
for c in C:
    v = [ok(r, c) for r in Q if c in r['res']]; print(f'{c:80s} {np.mean(v):.3f} (n {len(v)})')
def vb(sel, a, b):
    by = collections.defaultdict(list)
    for r in sel:
        if a in r['res'] and b in r['res']: by[r['video']].append(ok(r, a) - ok(r, b))
    ks = list(by); tot = np.array([sum(by[k]) for k in ks]); cnt = np.array([len(by[k]) for k in ks]); bs = []
    for _ in range(2000): i = rng.integers(0, len(ks), len(ks)); bs.append(tot[i].sum() / cnt[i].sum())
    return f'{tot.sum() / cnt.sum():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (n {cnt.sum()})'
k1, k2, k3, k4 = [c for c in C if c[:2] in ('1 ', '2 ', '3 ', '4 ')]
print('== paired (video bootstrap)')
for a, b, nm in [(k2, k1, 're-watch with old memory minus stored KV'), (k3, k1, 'fresh state, original positions minus stored KV'), (k4, k1, 'fresh state, small positions minus stored KV'),
                 (k4, k3, 'small minus original positions (both fresh state)'), (k3, k2, 'fresh state minus old memory (both re-fed)'), (k1, 'full KV (other run)', 'stored KV minus full KV')]:
    print(f'   {nm:55s}', vb(Q, a, b))
print('== by evidence span')
for lo, hi in [(0, 30), (30, 120), (120, 601)]:
    sel = [r for r in Q if lo <= r['b'] - r['a'] < hi]
    print(f'  span {lo}-{hi} s n {len(sel)}: ' + ' | '.join(f'{c[:2]}{np.mean([ok(r, c) for r in sel]):.3f}' for c in [k1, k2, k3, k4]) + f' | 3-1 {vb(sel, k3, k1)} | 4-3 {vb(sel, k4, k3)}')
