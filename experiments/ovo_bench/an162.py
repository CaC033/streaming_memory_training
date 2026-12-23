"""ovo-162 analysis (2026-12-24): accuracy of the 11 scoring rules of the 2B window sweep, full LVBench.
Paired against base (= Later-Use Memory, votes for 8 s then frozen), video-level bootstrap (2,000 draws, seed 162). Same numbers as
results/r162/q162_prelim.py (the 2026-12-14 quick table) plus: run checks, GPU types, mean window per rule, other-video control.
Usage: python3 an162.py [results/r162/lvb]"""
import json, glob, os, sys, collections, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results/r162/lvb')
rows, vrows = [], []
for f in sorted(glob.glob(os.path.join(D, '*.jsonl'))):
    if f.endswith('.other.jsonl'): continue
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'q': rows.append(r)
        elif r.get('kind') == 'video': vrows.append(r)
vids = sorted({r['video'] for r in rows}); vix = {v: i for i, v in enumerate(vids)}
print('questions', len(rows), 'videos', len(vids), 'video rows', len(vrows))
print('GPU types (videos):', dict(collections.Counter(r['gpu'] for r in vrows)))
sm = [r['smoke'] for r in vrows if r.get('smoke', {}).get('pass') is not None]   # checks run on each part's first video only
print('videos with run checks:', len(sm), '| all pass:', all(s['pass'] is True for s in sm), '| stream150(base) == stream100 bitwise on all:',
      all(s.get('stream150_base_eq_stream100') is True for s in sm))
win = collections.defaultdict(list)
for r in vrows:
    for k, v in r['sec'].items():
        if k.startswith('win_'): win[k[4:]].append(v)
print('mean window per rule (s, mean over videos):', {k: round(float(np.mean(v)), 2) for k, v in win.items()})
names = sorted({k.split('@')[0] for r in rows for k in r['lg']}, key=lambda s: (s != 'base', s))
def corr(r, n, k): return int(int(np.argmax(r['lg'][f'{n}@o{k}'])) == (int(r['gt']) - k) % 4)
rng = np.random.default_rng(162); B = [rng.integers(0, len(vids), len(vids)) for _ in range(2000)]
v = np.array([vix[r['video']] for r in rows])
def boot(d, vv=v):
    sv = np.bincount(vv, weights=d, minlength=len(vids)); nv = np.bincount(vv, minlength=len(vids))
    bs = [sv[b].sum() / max(nv[b].sum(), 1) * 100 for b in B]
    return f"{d.mean()*100:+6.2f} [{np.percentile(bs, 2.5):+6.2f}, {np.percentile(bs, 97.5):+6.2f}]"
out = {}
for n in names:
    if any(f'{n}@o0' not in r['lg'] for r in rows): print('skip', n, '(not on every question)'); continue
    out[n] = (np.array([corr(r, n, 0) for r in rows]), np.array([np.mean([corr(r, n, k) for k in range(4)]) for r in rows]))
b0, ba = out['base']
print(f"\n| stream | correct (orig.) | orig. % | mean of 4 orders % | orig. - base [95% CI] | 4-order mean - base [95% CI] | flips +/- vs base |")
print('|---|---|---|---|---|---|---|')
for n, (o0, avg) in out.items():
    up = int(((o0 == 1) & (b0 == 0)).sum()); dn = int(((o0 == 0) & (b0 == 1)).sum())
    print(f"| {n} | {int(o0.sum())} | {o0.mean()*100:.2f} | {avg.mean()*100:.2f} | {boot(o0 - b0) if n != 'base' else '-'} | "
          f"{boot(avg - ba) if n != 'base' else '-'} | {f'+{up} / -{dn}' if n != 'base' else '-'} |")
oth = {}
for f in glob.glob(os.path.join(D, '*.other.jsonl')):
    for l in open(f):
        r = json.loads(l); oth[str(r['id'])] = r['lg']
sub = [(r, r['lg'] if 'other@o0' in r['lg'] else oth.get(str(r['id']))) for r in rows]
sub = [(r, g) for r, g in sub if g is not None and 'other@o0' in g]
o = np.array([int(int(np.argmax(g['other@o0'])) == int(r['gt'])) for r, g in sub]); bb = np.array([corr(r, 'base', 0) for r, _ in sub])
vv = np.array([vix[r['video']] for r, _ in sub])
print(f"\nother-video read (base store replaced by another video's): questions {len(sub)}, videos {len(set(vv.tolist()))}; "
      f"base {bb.mean()*100:.2f} %, other {o.mean()*100:.2f} %, base - other {boot(bb - o, vv)}, flips +{int(((bb==1)&(o==0)).sum())} / -{int(((bb==0)&(o==1)).sum())}")
# T004 section 0 rules (written before the run): per-token rule vs the fixed window nearest its mean length (4-order mean, then original)
print('\nper-token rule vs nearest fixed window (4-order mean | original order):')
for a, c in (('rank_settles', 'w2'), ('halflife', 'w2'), ('halflife', 'w4'), ('per_head', 'w4')):
    print(f"  {a} - {c}: {boot(out[a][1] - out[c][1])} | {boot(out[a][0] - out[c][0])}")
# split by video length (T004 section 8), stream minus base, 4-order mean
nC = {r['video']: int(r['nC']) for r in vrows}
grp = np.array([0 if nC[r['video']] < 3600 else 1 if nC[r['video']] < 5400 else 2 for r in rows])
print('\nby video length, stream - base, 4-order mean [95% CI]; groups < 60 min / 60-90 min / > 90 min, questions:', [int((grp == g).sum()) for g in range(3)])
for n in out:
    if n in ('base', 'Q'): continue
    cells = []
    for g in range(3):
        m = grp == g; cells.append(boot((out[n][1] - ba)[m], v[m]))
    print(f"| {n} | " + ' | '.join(cells) + ' |')
