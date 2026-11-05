"""ovo-70 summary (Spartan, videoGen python): python an69.py results/r69 results/r66/groups54.csv"""
import sys, json, glob, numpy as np, pandas as pd
D, G = sys.argv[1:3]
rows = [json.loads(l) for f in sorted(glob.glob(f'{D}/v/*.jsonl')) for l in open(f)]
vrows = [r for r in rows if r['kind'] == 'video']; rows = [r for r in rows if r['kind'] == 'q']
RD = ['S1', 'B0', 'B1', 'B2']
rec = []
for r in rows:
    d = dict(id=r['id'], video=r['video'], task=r['task'], gt=r['gt'], nC=r['nC'])
    for k in RD:
        lg = np.array(r['R'][k]['lg']); d[f'c_{k}'] = int(int(lg.argmax()) == r['gt']); d[f'm_{k}'] = float(lg[r['gt']] - np.delete(lg, r['gt']).max())
        cv = (r['cov'] or {}).get(k)
        d[f'evany_{k}'] = cv['ev_tok_any'] if cv else np.nan; d[f'evearly_{k}'] = cv['ev_tok_early'] if cv else np.nan
        sh = r['R'][k]['sh']; d[f'shev_{k}'] = float(np.mean([np.mean(sh[l][0]) for l in sh]))
    rec.append(d)
T = pd.DataFrame(rec).sort_values('id').reset_index(drop=True)
T['grp'] = T['id'].map(pd.read_csv(G).set_index('id')['n54_group'])
uv = np.unique(T.video); vix = {v: np.where(T.video.values == v)[0] for v in uv}; rng = np.random.default_rng(0)
BI = [rng.integers(0, len(uv), len(uv)) for _ in range(2000)]
def boot(x, m, pp):
    x = np.asarray(x, float); m = np.asarray(m, bool); f = (lambda a: 100 * a.mean()) if pp else (lambda a: a.sum())
    if not m.any(): return (float('nan'),) * 3
    bs = [f(x[ii][m[ii]]) for b in BI for ii in [np.concatenate([vix[uv[j]] for j in b])] if m[ii].any()]
    lo, hi = np.percentile(bs, [2.5, 97.5]); return f(x[m]), lo, hi
F = lambda t, d=1: f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]'
o = []; P = lambda *a: o.append(' '.join(str(x) for x in a))
GR = [('all', np.ones(len(T), bool))] + [(g, (T.grp == g).values) for g in ('right', 'strict_lost', 'reverse', 'other', 'wide_only')]
P('questions', len(T), 'videos', len(uv))
P('entries total per video (B0, B1, B2, B3) mean:', [round(float(np.mean([v['cell_stream'][m]['entries_total'] for v in vrows]))) for m in ('B0', 'B1', 'B2')], '; recent mismatch', sum(v['cell_stream'][m]['recent_mismatch'] for v in vrows for m in ('B0', 'B1', 'B2')))
P('\n| reading | ' + ' | '.join(f'{g} ({int(m.sum())})' for g, m in GR) + ' |'); P('|---' * (len(GR) + 1) + '|')
for k in RD: P(f'| {k} | ' + ' | '.join(str(int(T[f"c_{k}"][m].sum())) for _, m in GR) + ' |')
P('\n## paired differences: count [95%]; all also pp and margin/q')
for a, b in [('B1', 'B0'), ('B2', 'B0'), ('B1', 'S1'), ('B1', 'B2'), ('B0', 'S1')]:
    x = T[f'c_{a}'] - T[f'c_{b}']; mm = boot(T[f'm_{a}'] - T[f'm_{b}'], GR[0][1], False)
    P(f'{a} - {b}: all {F(boot(x, GR[0][1], False))} = {F(boot(x, GR[0][1], True))} pp, margin/q {F(tuple(z / len(T) for z in mm), 3)}; ' + '; '.join(f'{g} {F(boot(x, m, False))}' for g, m in GR[1:]))
P('\n## four-cell B1 vs B0 (both, only B1, only B0, neither):', int(((T.c_B1 == 1) & (T.c_B0 == 1)).sum()), int(((T.c_B1 == 1) & (T.c_B0 == 0)).sum()), int(((T.c_B1 == 0) & (T.c_B0 == 1)).sum()), int(((T.c_B1 == 0) & (T.c_B0 == 0)).sum()))
P('\n| task | n | ' + ' | '.join(f'{k} %' for k in RD) + ' | B1-B0 pp |'); P('|---' * (len(RD) + 3) + '|')
for t in sorted(T.task.unique()):
    m = (T.task == t).values; P(f'| {t} | {int(m.sum())} | ' + ' | '.join(f'{100 * T[f"c_{k}"][m].mean():.1f}' for k in RD) + f' | {F(boot(T.c_B1 - T.c_B0, m, True))} |')
P('\n| video length | n q | ' + ' | '.join(f'{k} %' for k in RD) + ' | B1-B0 pp | B2-B0 pp | B1-S1 pp |'); P('|---' * (len(RD) + 5) + '|')
for nm, lo, hi in (('<45 min', 0, 2700), ('45-70 min', 2700, 4200), ('70-100 min', 4200, 6000), ('>100 min', 6000, 10**9)):
    m = ((T.nC >= lo) & (T.nC < hi)).values
    P(f'| {nm} ({len(set(T.video[m]))} videos) | {int(m.sum())} | ' + ' | '.join(f'{100 * T[f"c_{k}"][m].mean():.1f}' for k in RD) + f' | {F(boot(T.c_B1 - T.c_B0, m, True))} | {F(boot(T.c_B2 - T.c_B0, m, True))} | {F(boot(T.c_B1 - T.c_S1, m, True))} |')
P('\n## evidence coverage (mean over q): token in >=1 cell (all layers / early 4 layers); evidence attention share of last query')
for k in RD: P(k, round(float(T[f'evany_{k}'].mean()), 4), round(float(T[f'evearly_{k}'].mean()), 4), round(float(T[f'shev_{k}'].mean()), 4))
P('old tokens in >=1 cell (video mean, all / early):', {k: (round(float(np.mean([v['stats'][k]['cover_any'] for v in vrows])), 4), round(float(np.mean([v['stats'][k]['cover_early'] for v in vrows])), 4)) for k in RD})
P('GPU video seconds total', round(sum(v['sec_total'] for v in vrows)), {k: round(sum(v['sec'].get(f'{k}_stream', 0) for v in vrows)) for k in RD})
open(f'{D}/an70_out.txt', 'w').write('\n'.join(o) + '\n'); T.to_csv(f'{D}/an70_perq.csv', index=False); print('\n'.join(o))
