"""ovo-71 analysis. usage: python an71.py <dir with v/*.jsonl> <r65 dir (an65_perq.csv)> <r68 dir> <out prefix>
Fusion: option log-softmax (over the 4 letter scores) of two readings added, weight w on the second (w = 1 preregistered, 0.5 sensitivity).
Bootstrap: 2000 resamples of videos (seed 0). Prints summary tables; writes <out>_perq.csv, <out>_summary.json, <out>_out.txt."""
import sys, json, glob, csv, numpy as np
D, R65, R68, OUT = sys.argv[1:5]
rows, vrows = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vrows).append(r)
rows.sort(key=lambda r: r['id'])
G = {int(r['id']): r for r in csv.DictReader(open(f'{R65}/an65_perq.csv'))}
C68 = {}
for f in glob.glob(f'{R68}/v/*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['kind'] == 'q': C68[r['id']] = r['R']
BASE = [k for k in ['S1', 'C0', 'D6', 'C1', 'X1', 'Q0', 'P1', 'P2', 'X1z'] if k in rows[0]['R']]
n = len(rows); vid = np.array([r['video'] for r in rows]); uv = sorted(set(vid)); vi = np.array([uv.index(v) for v in vid])
gt = np.array([r['gt'] for r in rows]); task = np.array([r['task'] for r in rows])
LG = {k: np.array([r['R'][k]['lg'] for r in rows], float) for k in BASE}
def ls(x): return x - np.log(np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True)) - x.max(1, keepdims=True)
for nm, a, b in (('F1', 'C0', 'P1'), ('F2', 'C0', 'P2'), ('F3', 'D6', 'P1')):
    LG[nm] = ls(LG[a]) + ls(LG[b]); LG[nm + 'h'] = ls(LG[a]) + 0.5 * ls(LG[b])
RD = BASE + ['F1', 'F2', 'F3', 'F1h', 'F2h', 'F3h']
NAME = {'S1': 'S1 store A (reference)', 'C0': 'C0 per-head 8192', 'D6': 'D6 C1 detail only (6144-ish + window)', 'C1': 'C1 pool in same softmax at time positions',
        'X1': 'X1 pool as front block, own positions, same softmax', 'Q0': 'Q0 question only', 'P1': 'P1 own coarse only', 'P2': 'P2 other-video coarse only',
        'X1z': 'X1 code path, zero shift (smoke)', 'F1': 'F1 C0 + P1 (w 1)', 'F2': 'F2 C0 + P2 (w 1)', 'F3': 'F3 D6 + P1 (w 1)', 'F1h': 'F1 w 0.5', 'F2h': 'F2 w 0.5', 'F3h': 'F3 w 0.5'}
COR = {k: (LG[k].argmax(1) == gt).astype(int) for k in RD}
def marg(lg): m = lg.copy(); g = lg[np.arange(n), gt]; m[np.arange(n), gt] = -1e9; return g - m.max(1)
MAR = {k: marg(LG[k]) for k in RD}
grp = np.array(['strict' if G[r['id']]['strict'] == 'True' else 'reverse' if G[r['id']]['reverse'] == 'True' else 'bothright' if G[r['id']]['bothright'] == 'True' else 'other' for r in rows])
GR = [('all', np.ones(n, bool)), ('strict', grp == 'strict'), ('reverse', grp == 'reverse'), ('bothright', grp == 'bothright'), ('other', grp == 'other')]
GL = {'all': 'all', 'strict': 'full KV right, A wrong', 'reverse': 'A right, full KV wrong', 'bothright': 'both right', 'other': 'rest'}
rng = np.random.default_rng(0); NB = 2000; BI = rng.integers(0, len(uv), (NB, len(uv)))
W = np.stack([np.bincount(b, minlength=len(uv)) for b in BI])
def boot(x, m, mean=False):
    x = np.asarray(x, float) * m; s = np.bincount(vi, weights=x, minlength=len(uv)); c = np.bincount(vi, weights=m.astype(float), minlength=len(uv))
    if not mean: pt = s.sum(); bs = W @ s
    else: pt = 100 * s.sum() / c.sum(); bs = 100 * (W @ s) / np.maximum(W @ c, 1)
    lo, hi = np.percentile(bs, [2.5, 97.5]); return pt, lo, hi
f1 = lambda t, d=1: f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]'
out = []; P = lambda *a: (out.append(' '.join(str(x) for x in a)), print(' '.join(str(x) for x in a)))
P('# ovo-71 analysis'); P('questions', n, 'videos', len(uv), 'readings', RD); P('groups', {g: int(m.sum()) for g, m in GR})
for a, b in (('C0', 'C0'), ('C1', 'C1'), ('D6', 'D6')):
    ii = [i for i, r in enumerate(rows) if r['id'] in C68]
    if ii and a in LG:
        d = np.array([np.abs(np.array(C68[rows[i]['id']][b]['lg']) - LG[a][i]).max() for i in ii]); ag = np.mean([int(np.argmax(C68[rows[i]['id']][b]['lg'])) == LG[a][i].argmax() for i in ii])
        P(f'{a} vs ovo-68 {b}: answer agreement %.4f (n %d), exact-zero share %.3f' % (ag, len(ii), np.mean(d == 0)))
if 'X1z' in LG: P('X1z vs C1 max|dlogit| %.4f' % np.abs(LG['X1z'] - LG['C1']).max())
# bytes
kv = np.array([v['bytes']['kv_entry'] for v in vrows]); P0 = np.array([v['P'] for v in vrows])
b0 = np.array([v['bytes']['C0_entries'] for v in vrows]) * kv + np.array([v['bytes']['main_lin'] for v in vrows])
bp = (P0 + np.array([v['bytes']['pool_entries'] for v in vrows])) * kv + np.array([v['bytes']['slow_lin'] for v in vrows])
bd6 = np.array([v['bytes']['C1_detail_entries'] for v in vrows]) * kv + np.array([v['bytes']['main_lin'] for v in vrows])
P('\n## bytes per video (mean over videos, MB; ratio to C0)')
P('kv bytes per entry (all 8 layers) %d; main DeltaNet state %.1f MB; slow DeltaNet state %.1f MB' % (kv[0], vrows[0]['bytes']['main_lin'] / 1e6, vrows[0]['bytes']['slow_lin'] / 1e6))
for nm, x in (('C0', b0), ('P1 / P2 (prefix + pool + slow DeltaNet)', bp), ('C1 / X1 (detail + pool + main DeltaNet)', bd6 + (bp - P0 * kv - np.array([v['bytes']['slow_lin'] for v in vrows]))),
              ('F1 / F2 (C0 + P)', b0 + bp), ('F3 (D6 + P1)', bd6 + bp)):
    P(f'{nm}: {x.mean() / 1e6:.1f} MB, ratio {np.mean(x / b0):.3f}')
P('\n## correct count per reading and group (accuracy %)')
P('| reading | ' + ' | '.join(f'{GL[g]} ({int(m.sum())})' for g, m in GR) + ' |'); P('|---' * (len(GR) + 1) + '|')
for k in RD: P(f'| {k} {NAME[k]} | ' + ' | '.join(f'{int(COR[k][m].sum())} ({100 * COR[k][m].mean():.1f})' for g, m in GR) + ' |')
CMP = [('P1', 'Q0'), ('P1', 'P2'), ('P2', 'Q0'), ('F1', 'C0'), ('F1', 'F2'), ('F2', 'C0'), ('F3', 'C0'), ('F1h', 'C0'), ('F1h', 'F2h'), ('F3h', 'C0'),
       ('X1', 'C1'), ('X1', 'C0'), ('C1', 'C0'), ('D6', 'C0'), ('F3', 'D6'), ('Q0', 'C0')]
CMP = [c for c in CMP if c[0] in RD and c[1] in RD]
P('\n## paired comparisons, all questions: more right (count) [95% video bootstrap]; pp; margin; only first / only second right')
P('| comparison | more right | pp | margin diff | only first | only second |'); P('|---|---|---|---|---|---|')
SUM = {}
for a, b in CMP:
    m = np.ones(n, bool); d = COR[a] - COR[b]; cnt = boot(d, m); pp = boot(d, m, True); md = tuple(x / 100 for x in boot(MAR[a] - MAR[b], m, True))
    P(f'| {a} − {b} | {f1(cnt, 0)} | {f1(pp)} | {f1(md, 2)} | {int(((COR[a] == 1) & (COR[b] == 0)).sum())} | {int(((COR[a] == 0) & (COR[b] == 1)).sum())} |')
    SUM[f'{a}-{b}'] = dict(count=cnt, pp=pp, groups={g: boot(d, mm) for g, mm in GR[1:]})
P('\n## by group (more right, count [95%])')
P('| comparison | ' + ' | '.join(f'{GL[g]} ({int(m.sum())})' for g, m in GR[1:]) + ' |'); P('|---' * len(GR) + '|')
for a, b in CMP: P(f'| {a} − {b} | ' + ' | '.join(f1(SUM[f"{a}-{b}"]["groups"][g], 0) for g, m in GR[1:]) + ' |')
TT = sorted(set(task), key=lambda t: -np.sum(task == t)); SHOW = ['C0', 'Q0', 'P1', 'P2', 'F1', 'F2', 'F3', 'C1', 'X1']
P('\n## by question type: correct counts and differences (count [95%])')
P('| type (n) | ' + ' | '.join(SHOW) + ' | P1−Q0 | P1−P2 | F1−C0 | F1−F2 | X1−C1 |'); P('|---' * (len(SHOW) + 6) + '|')
for t in TT:
    m = task == t
    P(f'| {t} ({int(m.sum())}) | ' + ' | '.join(str(int(COR[k][m].sum())) for k in SHOW) + ' | ' + ' | '.join(f1(boot(COR[a] - COR[b], m), 0) for a, b in [('P1', 'Q0'), ('P1', 'P2'), ('F1', 'C0'), ('F1', 'F2'), ('X1', 'C1')]) + ' |')
P('\n## attention share of the last question token (mean over 8 layers x 16 heads)')
P('| reading | detail | recent | coarse | evidence fine | evidence coarse |'); P('|---|---|---|---|---|---|')
SH = {}
for k in [x for x in BASE if x != 'Q0']:
    A = np.array([[r['R'][k]['sh'][str(li)] for li in sorted(map(int, r['R'][k]['sh']))] for r in rows]); SH[k] = A
    P(f'| {k} | ' + ' | '.join(f'{x:.4f}' for x in A.mean((0, 1, 3))) + ' |')
for k in [x for x in ('C1', 'X1', 'P1', 'P2') if x in SH]: P('coarse share per layer', k, [round(float(x), 4) for x in SH[k][:, :, 2, :].mean((0, 2))])
with open(f'{OUT}_perq.csv', 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['id', 'video', 'task', 'gt', 'group'] + [f'c_{k}' for k in RD] + [f'm_{k}' for k in RD])
    for i, r in enumerate(rows): w.writerow([r['id'], r['video'], r['task'], r['gt'], grp[i]] + [int(COR[k][i]) for k in RD] + [round(float(MAR[k][i]), 4) for k in RD])
json.dump(dict(n=n, acc={k: float(COR[k].mean()) for k in RD}, cmp={k: {'count': list(v['count']), 'pp': list(v['pp']), 'groups': {g: list(x) for g, x in v['groups'].items()}} for k, v in SUM.items()},
               gpu_sec=sum(v['sec_total'] for v in vrows)), open(f'{OUT}_summary.json', 'w'), indent=1, default=float)
open(f'{OUT}_out.txt', 'w').write('\n'.join(out) + '\n')
