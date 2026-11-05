import json, glob, numpy as np, collections
rng = np.random.default_rng(0); L = 'ABCD'
R = {}
for f in glob.glob('results/lvb_route3/p*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'q': R[r['uid']] = r
E = {}
for f in glob.glob('results/lvb_evonly/p*.jsonl'):
    for l in open(f): r = json.loads(l); E[r['uid']] = r
for u, r in R.items():
    if u in E: r['res']['evidence only clip (clean state, other run)'] = E[u]['res']['evidence only, 1 fps, 320x240']
print('questions', len(R), 'videos', len({r['video'] for r in R.values()}))
ok = lambda r, c: float(int(np.argmax(r['res'][c])) == L.index(r['answer']))
conds = []
for r in R.values():
    for c in r['res']:
        if c not in conds: conds.append(c)
def vb(sel, a, b):
    by = collections.defaultdict(list)
    for r in sel:
        if a in r['res'] and b in r['res']: by[r['video']].append(ok(r, a) - ok(r, b))
    ks = list(by); tot = np.array([sum(by[k]) for k in ks]); cnt = np.array([len(by[k]) for k in ks]); bs = []
    for _ in range(2000): i = rng.integers(0, len(ks), len(ks)); bs.append(tot[i].sum() / cnt[i].sum())
    return f'{tot.sum() / cnt.sum():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (n {cnt.sum()})'
def table(sel, title):
    print('==', title, 'n', len(sel))
    for c in conds:
        v = [ok(r, c) for r in sel if c in r['res']]
        if v: print(f'   {c:95s} {np.mean(v):.3f} (n {len(v)})')
allq = list(R.values()); evq = [r for r in allq if r['ev_evicted'] > 0]
table(allq, 'all questions'); table(evq, 'questions whose evidence was evicted')
print('== paired, video bootstrap (evicted-evidence questions)')
F = 'full KV'; EV = 'window + all evidence KV (whole-video state)'; CL = 'evidence only clip (clean state, other run)'
for B in [4096, 8192]:
    a = f'window + {B} tokens by full-context question attention, per layer'; o = f'window + {B} tokens by old bound (window-context question, all tokens, shared)'
    print(f'   H1 {B}: full-context selection minus full KV', vb(evq, a, F)); print(f'      old bound minus full KV', vb(evq, o, F)); print(f'      full-context minus old bound', vb(evq, a, o))
print('   H2: window + all evidence KV (whole-video state) minus full KV', vb(evq, EV, F))
print('       evidence-only clip (clean state) minus window + all evidence KV', vb(evq, CL, EV))
print('       evidence-only clip minus full KV (same questions)', vb(evq, CL, F))
print('== where the selected tokens land (mean over evicted-evidence questions)')
for k in sorted({k for r in evq for k in r['diag'] if k.startswith('evidence')}):
    v = [r['diag'][k] for r in evq if k in r['diag']]; print(f'   {k:60s} {np.mean(v):.4f}')
