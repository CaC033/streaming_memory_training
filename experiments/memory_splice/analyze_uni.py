import json, glob, sys, numpy as np
F = sys.argv[1] if len(sys.argv) > 1 else 'results/lvb_unified'
R = [json.loads(l) for f in sorted(glob.glob(f'{F}/fold*.jsonl')) for l in open(f)]
R = [r for r in R if r.get('kind') == 'q']
conds = list(R[0]['res'].keys()); vids = sorted({r['video'] for r in R}); vi = {v: i for i, v in enumerate(vids)}
ok = {c: np.array(['ABCD'[int(np.argmax(r['res'][c]))] == r['answer'] for r in R], float) for c in conds}
V = np.array([vi[r['video']] for r in R]); rng = np.random.default_rng(0); B = [rng.integers(0, len(vids), len(vids)) for _ in range(2000)]
def ci(d):
    s = np.bincount(V, d, len(vids)); n = np.bincount(V, minlength=len(vids)); bs = [s[b].sum() / n[b].sum() for b in B]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
print(f'questions {len(R)}, videos {len(vids)}')
for c in conds: print(f'{ok[c].mean():.4f}  {c}')
P = [('base, grouped representatives + count 4096', 'base, most-used tokens 4096', 'fixed-capacity replication (>= +0.02)'),
     ('reader trained on grouped, grouped representatives + count 4096', 'base, grouped representatives + count 4096', 'stacking 1: reader on top of grouped (>= +0.02)'),
     ('reader trained on grouped, grouped representatives + count 4096', 'reader trained on tokens, most-used tokens 4096', 'stacking 2: grouped on top of reader (>= +0.02)'),
     ('reader trained on tokens, most-used tokens 4096', 'base, most-used tokens 4096', 'reader on tokens (replication of +0.038)'),
     ('base, grouped representatives + count 4096', 'base, grouped representatives without count 4096', 'count matters'),
     ('base, grouped representatives + count 4096', 'base, grouped representatives + count 4096 of another video', 'own vs other video store (base)'),
     ('reader trained on grouped, grouped representatives + count 4096', 'reader trained on grouped, grouped representatives + count 4096 of another video', 'own vs other video store (reader)'),
     ('reader trained on grouped, grouped representatives + count 4096', 'base, most-used tokens 4096', 'full design vs most-used tokens'),
     ('reader trained on grouped, grouped representatives + count 4096', 'base, window only', 'full design vs window only')]
for C in [1024, 2048, 8192]: P.append((f'base, grouped representatives + count {C}', f'base, most-used tokens {C}', f'grouped - tokens at {C}'))
print('\ncontrasts (video-bootstrap 95% CI)')
for a, b, nm in P:
    if a in ok and b in ok:
        m, lo, hi = ci(ok[a] - ok[b]); print(f'{m:+.4f} [{lo:+.4f}, {hi:+.4f}]  {nm}')
if 'full KV (teacher)' in ok: print('\nfull KV teacher', round(ok['full KV (teacher)'].mean(), 4))
ne = {}
for r in R:
    for k, n in r['n_entries'].items(): ne.setdefault(k, []).append(n)
print('mean entries read:', {k: int(np.mean(v)) for k, v in ne.items()})
