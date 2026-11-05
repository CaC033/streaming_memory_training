"""ovo-67 summary (Spartan, videoGen python): python an67.py results/r67 results/r66/groups54.csv [results/r66]"""
import sys, json, glob, numpy as np, pandas as pd
D, G = sys.argv[1:3]; D66 = sys.argv[3] if len(sys.argv) > 3 else None
rows = [json.loads(l) for f in sorted(glob.glob(f'{D}/v/*.jsonl')) for l in open(f)]
vrows = [r for r in rows if r['kind'] == 'video']; rows = [r for r in rows if r['kind'] == 'q']
RD = [f'{s}_{r}' for s in ('S1', 'S3') for r in ('R0', 'R1', 'R2')]
rec = []
for r in rows:
    d = dict(id=r['id'], video=r['video'], task=r['task'], gt=r['gt'])
    for k in RD:
        lg = np.array(r['R'][k]['lg']); d[f'c_{k}'] = int(int(lg.argmax()) == r['gt']); d[f'p_{k}'] = int(lg.argmax())
        sh = r['R'][k]['sh']
        for j, nm in enumerate(('ev', 'old', 'rec')): d[f'{nm}_{k}'] = float(np.mean([np.mean(sh[l][j]) for l in sh]))
    rec.append(d)
T = pd.DataFrame(rec).sort_values('id').reset_index(drop=True)
T['grp'] = T['id'].map(pd.read_csv(G).set_index('id')['n54_group'])
if D66:
    p66 = {}
    for f in glob.glob(f'{D66}/v/*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            if r['kind'] == 'q': p66[r['id']] = {k: int(np.argmax(r['R'][k]['lg'])) for k in ('S1', 'S3')}
    for k in ('S1', 'S3'): T[f'p66_{k}'] = T['id'].map(lambda i: p66.get(i, {}).get(k, -1))
uv = np.unique(T.video); vix = {v: np.where(T.video.values == v)[0] for v in uv}; rng = np.random.default_rng(0)
BI = [rng.integers(0, len(uv), len(uv)) for _ in range(2000)]
def boot(x, m, pp):
    x = np.asarray(x, float); m = np.asarray(m, bool); f = (lambda a: 100 * a.mean()) if pp else (lambda a: a.sum())
    if not m.any(): return (float('nan'),) * 3
    bs = [f(x[ii][m[ii]]) for b in BI for ii in [np.concatenate([vix[uv[j]] for j in b])] if m[ii].any()]
    lo, hi = np.percentile(bs, [2.5, 97.5]); return f(x[m]), lo, hi
F = lambda t, d=1: f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]'
o = []; P = lambda *a: o.append(' '.join(str(x) for x in a))
P('questions', len(T), 'videos', len(uv))
if D66:
    for k in ('S1', 'S3'): P(f'{k}_R0 vs ovo-66 {k} answer agreement', round(float((T[f"p_{k}_R0"] == T[f"p66_{k}"]).mean()), 4))
P('\n| reading | ' + ' | '.join(['all 1549', 'right 722', 'strict_lost 175', 'reverse 114', 'other 516', 'wide_only 22']) + ' |'); P('|---' * 7 + '|')
GR = [('all', np.ones(len(T), bool))] + [(g, (T.grp == g).values) for g in ('right', 'strict_lost', 'reverse', 'other', 'wide_only')]
for k in RD: P(f'| {k} | ' + ' | '.join(str(int(T[f"c_{k}"][m].sum())) for _, m in GR) + ' |')
P('\n## paired differences: count [95%] (all: also pp)')
for a, b in [('S3_R1', 'S3_R0'), ('S3_R2', 'S3_R0'), ('S3_R1', 'S3_R2'), ('S1_R1', 'S1_R0'), ('S1_R2', 'S1_R0'), ('S1_R1', 'S1_R2'), ('S3_R0', 'S1_R0'), ('S3_R1', 'S1_R0')]:
    x = T[f'c_{a}'] - T[f'c_{b}']
    P(f'{a} - {b}: all {F(boot(x, GR[0][1], False))} = {F(boot(x, GR[0][1], True))} pp; ' + '; '.join(f'{g} {F(boot(x, m, False))}' for g, m in GR[1:]))
P('\n## four-cell S3_R1 vs S3_R0 (both, only R1, only R0, neither)')
for g, m in GR:
    a, b = T.c_S3_R1[m], T.c_S3_R0[m]; P(g, int(((a == 1) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum()))
P('\n## attention share of last query, mean over 8 layers x 16 heads (evidence, old store, recent)')
for g, m in GR[:4]: P(g, {k: (round(float(T[f'ev_{k}'][m].mean()), 4), round(float(T[f'old_{k}'][m].mean()), 4), round(float(T[f'rec_{k}'][m].mean()), 4)) for k in RD})
P('\n| task | n | ' + ' | '.join(f'{k} %' for k in ('S3_R0', 'S3_R1', 'S3_R2')) + ' | S3_R1-S3_R0 pp |'); P('|---' * 6 + '|')
for t in sorted(T.task.unique()):
    m = (T.task == t).values; P(f'| {t} | {int(m.sum())} | ' + ' | '.join(f'{100 * T[f"c_{k}"][m].mean():.1f}' for k in ('S3_R0', 'S3_R1', 'S3_R2')) + f' | {F(boot(T.c_S3_R1 - T.c_S3_R0, m, True))} |')
P('\nGPU video seconds total', round(sum(v['sec_total'] for v in vrows)), '; cells check', all(v['cell_stream']['S3']['deficit'] == 0 for v in vrows))
open(f'{D}/an67_out.txt', 'w').write('\n'.join(o) + '\n'); T.to_csv(f'{D}/an67_perq.csv', index=False); print('\n'.join(o))
