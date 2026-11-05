"""Analyse the text-memory pilot: accuracy per condition, paired differences with bootstrap over videos, per question type, Step 4 diagnostics."""
import json, glob, sys, numpy as np, collections
L = 'ABCD'
def load(pat):
    d = {}
    for f in glob.glob(pat):
        for l in open(f):
            try: x = json.loads(l)
            except Exception: continue
            if 'uid' in x and 'res' in x: d[x['uid']] = x
    return d
T = load('textmem/qa/p*.jsonl'); S = load('results/lvb_store/part*.jsonl'); EO = load('results/lvb_evonly/p*.jsonl')
U = sorted(T); print('text-memory questions', len(U), 'videos', len(set(T[u]['video'] for u in U)))
def corr(r, c): return float(L[int(np.argmax(r['res'][c]))] == r['answer'])
conds = list(T[U[0]]['res'].keys())
ext = {'window only (4K visual tokens)': (S, 'window only'), 'our KV store: later-use 5% + window': (S, 'stored later-use 5%'), 'full KV (all visual tokens)': (S, 'full KV'), 'question only (no video)': (EO, 'question only')}
A = {}
for c in conds: A[c] = {u: corr(T[u], c) for u in U}
for name, (src, c) in ext.items(): A[name] = {u: corr(src[u], c) for u in U if u in src and c in src[u]['res']}
vid = {u: T[u]['video'] for u in U}
def boot(a, b, n=5000, seed=0):
    us = [u for u in U if u in A[a] and u in A[b]]; vs = sorted(set(vid[u] for u in us)); byv = collections.defaultdict(list)
    for u in us: byv[vid[u]].append(A[a][u] - A[b][u])
    sums = np.array([sum(byv[v]) for v in vs]); cnt = np.array([len(byv[v]) for v in vs]); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vs), (n, len(vs))); bs = sums[idx].sum(1) / cnt[idx].sum(1)
    return sums.sum() / cnt.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(us)
ntok = collections.defaultdict(list)
for u in U:
    for c, n in T[u]['ntok'].items(): ntok[c].append(n)
out = []
out.append('## Accuracy (LVBench, %d questions, %d videos)\n' % (len(U), len(set(vid.values()))))
out.append('| condition | accuracy | n | mean prompt tokens |\n|---|---|---|---|')
for c in list(ext) + conds:
    n = len(A[c]); acc = np.mean(list(A[c].values())) if n else float('nan')
    out.append(f'| {c} | {acc:.3f} | {n} | {np.mean(ntok[c]):.0f} |' if c in ntok else f'| {c} | {acc:.3f} | {n} | |')
best8 = max([c for c in conds if c.endswith(', 8192') and not c.startswith('(check)')], key=lambda c: np.mean(list(A[c].values())))
pairs = [(best8, 'our KV store: later-use 5% + window'), (best8, 'full KV (all visual tokens)'), (best8, 'window only (4K visual tokens)'),
         ('all descriptions, no budget', 'full KV (all visual tokens)'), ('managed memory, no budget', 'full KV (all visual tokens)'),
         ('managed memory, no budget', 'all descriptions, no budget')]
for B in ('8192', '2048'):
    pairs += [(f'managed, step4 trained, {B}', f'managed, step4 frozen, {B}'), (f'managed, step4 trained, {B}', f'managed, similarity EMA, {B}'),
              (f'managed, step4 trained, {B}', f'managed, coverage, {B}'), (f'managed, step4 trained, {B}', f'managed, random, {B}'),
              (f'managed, coverage, {B}', f'descriptions only, coverage eviction, {B}'), (f'managed, coverage, {B}', 'managed memory, no budget')]
out.append(f'\n## Paired differences (bootstrap over videos, 95% CI); best 8k text condition = {best8}\n')
out.append('| A | B | A minus B | 95% CI | n |\n|---|---|---|---|---|')
for a, b in pairs:
    if a in A and b in A:
        m, lo, hi, n = boot(a, b); out.append(f'| {a} | {b} | {m:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {n} |')
chk = [c for c in conds if c.startswith('(check)')]
if chk:
    base = chk[0].replace('(check) single forward, ', '')
    agree = np.mean([np.argmax(T[u]['res'][chk[0]]) == np.argmax(T[u]['res'][base]) for u in U]); out.append(f'\nCheck: cached prefix vs single forward, same predicted letter on {agree:.3f} of questions ({base}).')
qt = collections.defaultdict(list)
for u in U:
    for t in T[u]['qtype']: qt[t].append(u)
show = ['full KV (all visual tokens)', 'our KV store: later-use 5% + window', 'all descriptions, no budget', 'managed memory, no budget', best8, 'managed, step4 trained, 8192', 'managed, step4 frozen, 8192']
out.append('\n## By question type\n'); out.append('| type | n | ' + ' | '.join(show) + ' |\n|' + '---|' * (len(show) + 2))
for t, us in sorted(qt.items()):
    out.append(f'| {t} | {len(us)} | ' + ' | '.join(f"{np.mean([A[c][u] for u in us if u in A[c]]):.3f}" for c in show) + ' |')
D = [json.loads(l) for f in glob.glob('textmem/qa/step4_p*.jsonl') for l in open(f)]
out.append('\n## Step 4 diagnostics (mean over videos)\n'); out.append('| head | budget | cos(predicted, next window) | cos(current, next) copy baseline | reuse AUC | items | ')
out.append('|---|---|---|---|---|---|')
for k in ['step4 frozen, 8192', 'step4 trained, 8192', 'step4 frozen, 2048', 'step4 trained, 2048']:
    xs = [d['diag'][k] for d in D if k in d['diag']]
    f = lambda key: np.nanmean([x[key] for x in xs if x[key] is not None]) if xs else float('nan')
    it = np.mean([d['nitems'].get('managed, ' + k, np.nan) for d in D])
    out.append(f"| {k.split(',')[0]} | {k.split(', ')[1]} | {f('cos_pred_next'):.3f} | {f('cos_copy_next'):.3f} | {f('reuse_auc'):.3f} | {it:.0f} |")
ops = collections.Counter()
for f in glob.glob('textmem/ops/*.jsonl'):
    for l in open(f):
        x = json.loads(l)
        if 'op' in x: ops[x['op']] += 1
out.append('\nOperation counts: ' + ', '.join(f'{k} {v}' for k, v in ops.most_common()))
txt = '\n'.join(out); print(txt); open('textmem/summary.md', 'w').write(txt + '\n')

