"""Main-table rows from the per-question files of finished runs (CPU, numpy only). Usage: python an_main_rows.py <165|165b|171|179|180>
Written 2026-12-24 for the reports of ovo-165, ovo-165b, ovo-171, ovo-179 (gemma-1, LVBench) and ovo-180 (gemma-1, Video-MME), whose tables were so far only in GitHub issues.
orig = original option order (main score); mean4 = mean accuracy over the cyclic orders; ordavg = each option's letter score averaged over the orders before the argmax
(analysis only); first% = share of first-option answers in the original order. Answer = argmax over the question's own options.
Differences: paired by question, 95% CI from a video-level bootstrap (10,000 draws, seed 0), not corrected for multiple comparisons; flips in the original order."""
import sys, json, glob, os, collections, numpy as np
B = os.path.dirname(os.path.abspath(__file__)); W = sys.argv[1]
long3 = lambda q: q['track']
lvlen = lambda q: '30-60 min' if q['realtime'] < 3600 else '60-90 min' if q['realtime'] < 5400 else '> 90 min'
C = {
 '165': dict(dirs=['r165/lvbv'], ours='base', rows=[('full', 'Full KV'), ('Q', 'Question only'), ('Brec', 'Recent'), ('Brand', 'Random'), ('DSorig', 'DeltaS (reimpl.)'), ('base', 'Later-Use Memory')], grp=long3),
 '171': dict(dirs=['r171/vmme_b'], ours='base', rows=[('base', 'Later-Use Memory'), ('Brand', 'Random'), ('Brec', 'Recent'), ('Q', 'Question only')], grp=long3),
 '179': dict(dirs=['rg1/lvb_full'], ours='ours', rows=[('Q', 'Question only'), ('native32', 'Native, 32 frames'), ('full', 'Full KV'), ('ours', 'Later-Use Memory'), ('rand', 'Random'), ('recent', 'Recent')], grp=lvlen),
 '180': dict(dirs=['rg1/vmme'], ours='ours', rows=[('Q', 'Question only'), ('native32', 'Native, 32 frames'), ('full', 'Full KV'), ('ours', 'Later-Use Memory'), ('rand', 'Random'), ('recent', 'Recent')], grp=long3),
}
def load(d):
    Q, V = {}, {}
    for f in sorted(glob.glob(f'{B}/results/{d}/*.jsonl')):
        for l in open(f):
            r = json.loads(l)
            if r['kind'] == 'q': assert r['id'] not in Q; Q[r['id']] = r
            else: V[r['video']] = r
    return Q, V
def score(q, nm):
    n = q['n']; L = [np.array(q['lg'][f'{nm}@o{o}'][:n]) for o in range(min(n, 4))]
    c = [float(int(np.argmax(l)) == (q['gt'] - o) % n) for o, l in enumerate(L)]
    avg = np.mean([[l[(j - o) % n] for j in range(n)] for o, l in enumerate(L)], 0)
    return c[0], np.mean(c), float(int(np.argmax(avg)) == q['gt']), float(int(np.argmax(L[0])) == 0)
class Set:
    def __init__(s, Q):
        s.Q = Q; v = sorted({q['video'] for q in Q}); s.vi = np.array([v.index(q['video']) for q in Q]); s.nv = len(v)
        s.W = np.random.default_rng(0).multinomial(s.nv, np.ones(s.nv) / s.nv, size=10000).astype(float); s.den = s.W @ np.bincount(s.vi, minlength=s.nv)
    def ci(s, x):
        b = 100 * (s.W @ np.bincount(s.vi, weights=x, minlength=s.nv)) / s.den; return '%+.1f [%+.1f, %+.1f]' % (100 * x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))
def vstat(V, tag):
    ck = [v.get('checks') or v.get('smoke') for v in V.values()]; ck = [c for c in ck if c]
    ps = [c.get('pass', c.get('ok')) if isinstance(c, dict) else c for c in ck]
    print(f"{tag}: {len(V)} videos; first-video checks recorded {len(ck)}, pass values {dict(collections.Counter(map(str, ps)))}; peak {max(v['gb_peak'] for v in V.values())} GB; per-video totals {sum(v['total'] for v in V.values()) / 3600:.2f} GPU-h; GPUs {dict(collections.Counter(v['gpu'] for v in V.values()))}")
def table(Q, rows, grp):
    A = {k: np.array([score(q, k) for q in Q]) for k, _ in rows}; g = np.array([grp(q) for q in Q]) if grp else None
    G = [x for x in ('8-15s', '15-60s', '3-10min', '15-60min', 'short', 'medium', 'long', '30-60 min', '60-90 min', '> 90 min') if g is not None and x in set(g)]
    if g is not None: assert set(G) == set(g), set(g)
    print(f"\n| read | right (orig) | orig | mean4 | ordavg | first% |" + ''.join(f' {x} (orig) |' for x in G) + '\n|---|---|---|---|---|---|' + '---|' * len(G))
    for k, nm in rows:
        a = A[k]; print(f'| {nm} | {int(a[:, 0].sum())} | ' + ' | '.join('%.1f' % (100 * a[:, i].mean()) for i in range(4)) + ' |' + ''.join(' %.1f |' % (100 * a[g == x, 0].mean()) for x in G))
    n = len(Q); print(f"questions {n}, truth is the first option {100 * np.mean([q['gt'] == 0 for q in Q]):.1f}%" + ''.join(f"; {x}: {int((g == x).sum())} q / {len({q['video'] for q, y in zip(Q, g) if y == x})} videos" for x in G))
    return A, g, G
def diffs(Q, A, pairs, g=None, G=()):
    S = Set(Q); sub = {x: Set([q for q, y in zip(Q, g) if y == x]) for x in G}
    print('\n| difference | orig | flips + / - | mean4 | ordavg |' + ''.join(f' {x} (orig) |' for x in G) + '\n|---|---|---|---|---|' + '---|' * len(G))
    for t, a, b in pairs:
        d = A[a] - A[b]; print(f'| {t} | {S.ci(d[:, 0])} | {int((d[:, 0] > 0).sum())} / {int((d[:, 0] < 0).sum())} | {S.ci(d[:, 1])} | {S.ci(d[:, 2])} |' + ''.join(f' {sub[x].ci(d[g == x, 0])} |' for x in G))
if W != '165b':
    c = C[W]; Qd, V = load(c['dirs'][0]); Q = [Qd[i] for i in sorted(Qd)]; print(f'# ovo-{W}: results/{c["dirs"][0]}'); vstat(V, 'run')
    A, g, G = table(Q, c['rows'], c['grp']); nm = dict(c['rows']); o = c['ours']
    P = [(f'Later-Use - {nm[k]}', o, k) for k, _ in c['rows'] if k != o]
    if 'native32' in nm: P += [('Full KV - Native', 'full', 'native32'), ('Random - Native', 'rand', 'native32')]
    diffs(Q, A, P, g, G)
    if W == '171':   # phase A (Later-Use + question only, another job) against phase B
        Q2, V2 = load('r171/vmme'); vstat(V2, '\nphase A'); assert set(Q2) == set(Qd); a = [int(np.argmax(Q2[i]['lg']['base@o0'][:Q2[i]['n']])) for i in sorted(Qd)]; b = [int(np.argmax(q['lg']['base@o0'][:q['n']])) for q in Q]
        print(f"phase A Later-Use right {int(sum(score(Q2[i], 'base')[0] for i in sorted(Qd)))}, phase B {int(A['base'][:, 0].sum())}; same answer on {100 * np.mean(np.array(a) == np.array(b)):.1f}% of questions")
else:
    Qs, V = load('r165/lvbv_budget'); Qb, _ = load('r165/lvbv'); Q = [Qs[i] for i in sorted(Qs)]; print('# ovo-165b: results/r165/lvbv_budget; the 8,192 rows come from results/r165/lvbv (another job)'); vstat(V, 'run')
    qa = np.mean([(score(Qs[i], 'Q')[0]) == (score(Qb[i], 'Q')[0]) for i in Qs]); print(f'question only, same correctness in both jobs: {100 * qa:.1f}%')
    for q in Q:
        for k in ('base', 'Brand'): q['lg'].update({f'{k}8k@o{o}': Qb[q['id']]['lg'][f'{k}@o{o}'] for o in range(min(q['n'], 4))})
    rows = [('Q', 'Question only')] + [(f'{k}{m}k', f'{t}, M = {n}') for m, n in ((8, '8,192'), (4, '4,096'), (2, '2,048')) for k, t in (('base', 'Later-Use Memory'), ('Brand', 'Random'))]
    A, g, G = table(Q, rows, None); diffs(Q, A, [(f'Later-Use - Random, M = {n}', f'base{m}k', f'Brand{m}k') for m, n in ((8, '8,192'), (4, '4,096'), (2, '2,048'))] + [(f'{t} {n} - 8,192', f'{k}{m}k', f'{k}8k') for k, t in (('base', 'Later-Use'), ('Brand', 'Random')) for m, n in ((4, '4,096'), (2, '2,048'))])
    S = Set(Q); L = {m: A[f'base{m}k'] - A[f'Brand{m}k'] for m in (8, 4, 2)}; print('\n| change of the lead over Random | orig | mean4 | ordavg |\n|---|---|---|---|')
    for t, x, y in (('lead at 4,096 - lead at 8,192', 4, 8), ('lead at 2,048 - lead at 8,192', 2, 8), ('lead at 2,048 - lead at 4,096 (same job)', 2, 4)): d = L[x] - L[y]; print(f'| {t} | ' + ' | '.join(S.ci(d[:, i]) for i in range(3)) + ' |')
