"""ovo-75 analysis. usage: python an75.py <dir with v/*.jsonl> <r65 dir (an65_perq.csv)> <r71 dir> <out prefix>
HPf{M} = option log-softmax(HPd{M}) + log-softmax(HPc{M}) (weight 1). Bootstrap 2000 resamples of videos (seed 0)."""
import sys, json, glob, csv, numpy as np
D, R65, R71, OUT = sys.argv[1:5]
rows, vrows = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vrows).append(r)
rows.sort(key=lambda r: r['id']); VR = {v['video']: v for v in vrows}
G = {int(r['id']): r for r in csv.DictReader(open(f'{R65}/an65_perq.csv'))}
R7 = {}
for f in glob.glob(f'{R71}/v/*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['kind'] == 'q': R7[r['id']] = r['R']
BASE = [k for k in ['H8192', 'P1', 'H2048', 'U2048', 'P2048', 'HPd2048', 'HPc2048', 'HPs2048', 'H1024', 'U1024', 'P1024', 'HPd1024', 'HPc1024', 'HPs1024', 'Hz1024'] if k in rows[0]['R']]
n = len(rows); vid = np.array([r['video'] for r in rows]); uv = sorted(set(vid)); vi = np.array([uv.index(v) for v in vid])
gt = np.array([r['gt'] for r in rows]); task = np.array([r['task'] for r in rows]); nC = np.array([r['nC'] for r in rows])
LG = {k: np.array([r['R'][k]['lg'] for r in rows], float) for k in BASE}
def ls(x): m = x.max(1, keepdims=True); return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
for M in (2048, 1024): LG[f'HPf{M}'] = ls(LG[f'HPd{M}']) + ls(LG[f'HPc{M}'])
RD = BASE + ['HPf2048', 'HPf1024']
COR = {k: (LG[k].argmax(1) == gt).astype(int) for k in RD}
def marg(lg): m = lg.copy(); g = lg[np.arange(n), gt]; m[np.arange(n), gt] = -1e9; return g - m.max(1)
MAR = {k: marg(LG[k]) for k in RD}
grp = np.array(['strict' if G[r['id']]['strict'] == 'True' else 'reverse' if G[r['id']]['reverse'] == 'True' else 'bothright' if G[r['id']]['bothright'] == 'True' else 'other' for r in rows])
GR = [('all', np.ones(n, bool)), ('strict', grp == 'strict'), ('reverse', grp == 'reverse'), ('bothright', grp == 'bothright'), ('other', grp == 'other')]
GL = {'all': 'all', 'strict': 'full KV right, A wrong', 'reverse': 'A right, full KV wrong', 'bothright': 'both right', 'other': 'rest'}
LB = [('<35 min', nC < 2100), ('35-50 min', (nC >= 2100) & (nC < 3000)), ('>=50 min', nC >= 3000)]
rng = np.random.default_rng(0); NB = 2000; BI = rng.integers(0, len(uv), (NB, len(uv))); W = np.stack([np.bincount(b, minlength=len(uv)) for b in BI])
def boot(x, m, mean=False):
    x = np.asarray(x, float) * m; s = np.bincount(vi, weights=x, minlength=len(uv)); c = np.bincount(vi, weights=m.astype(float), minlength=len(uv))
    if not mean: pt = s.sum(); bs = W @ s
    else: pt = 100 * s.sum() / max(c.sum(), 1); bs = 100 * (W @ s) / np.maximum(W @ c, 1)
    lo, hi = np.percentile(bs, [2.5, 97.5]); return pt, lo, hi
f1 = lambda t, d=1: f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]'
out = []; P = lambda *a: (out.append(' '.join(str(x) for x in a)), print(' '.join(str(x) for x in a)))
P('# ovo-75 analysis'); P('questions', n, 'videos', len(uv), 'readings', RD); P('groups', {g: int(m.sum()) for g, m in GR}, 'length bins', {g: (int(m.sum()), len(set(vid[m]))) for g, m in LB})
ii = [i for i, r in enumerate(rows) if r['id'] in R7]
for a, b in (('H8192', 'C0'), ('P1', 'P1')):
    if ii and a in LG: P(f'{a} vs ovo-71 {b}: answer agreement %.4f (n %d)' % (np.mean([int(np.argmax(R7[rows[i]['id']][b]['lg'])) == LG[a][i].argmax() for i in ii]), len(ii)))
if 'Hz1024' in LG: P('Hz1024 vs H1024 max|dlogit| %.4f' % np.abs(LG['Hz1024'] - LG['H1024']).max())
# bytes (per video mean)
def by(v, k):
    E = v['entries']; B = v['bytes']; kv = B['kv_entry']; ml = B['main_lin']; sl = B['slow_lin']; M = k[-4:]
    if k.startswith('HPf') or k.startswith('HPs'): return (E[f'HP{M}']['n_entries_end'] + E[f'HPc{M}']['pool']) * kv + ml + sl
    if k.startswith('HPd'): return E[f'HP{M}']['n_entries_end'] * kv + ml
    if k.startswith('HPc') or k.startswith('P'): e = E[k]; return (e['prefix'] + e['pool']) * kv + sl
    return E[k]['n_entries_end'] * kv + ml
P('\n## bytes per video (MB, mean over videos) and ratio to H of the same budget (mean of per-video ratios); entries at the end')
for k in [x for x in RD if x != 'Hz1024']:
    ref = 'H8192' if k in ('H8192', 'P1') else ('H' + k[-4:])
    b = np.array([by(v, k) for v in vrows]); r0 = np.array([by(v, ref) for v in vrows])
    E = vrows[0]['entries']; ek = k if k in E else ('HP' + k[-4:] if k[:3] in ('HPs', 'HPf', 'HPd') else k)
    ent = np.mean([v['entries'][ek].get('n_entries_end', 0) + v['entries'][ek].get('pool', 0) + (v['entries'].get('HPc' + k[-4:], {}).get('pool', 0) if k[:3] in ('HPs', 'HPf') else 0) for v in vrows])
    P(f'{k}: {b.mean() / 1e6:.1f} MB, ratio to {ref} {np.mean(b / r0):.3f}, mean entries {ent:.0f}')
for M in (2048, 1024):
    P(f'U{M} kept chunks at end: min/median/max', np.min([v['entries'][f"U{M}"]['u_chunks'] for v in vrows]), np.median([v['entries'][f"U{M}"]['u_chunks'] for v in vrows]), np.max([v['entries'][f"U{M}"]['u_chunks'] for v in vrows]),
      '; P pool frames min/max', min(v['info'][f'P{M}']['nframes'] for v in vrows), max(v['info'][f'P{M}']['nframes'] for v in vrows), '; HPc pool frames', min(v['info'][f'HPc{M}']['nframes'] for v in vrows), max(v['info'][f'HPc{M}']['nframes'] for v in vrows))
P('\n## correct count per reading and group (accuracy %)')
P('| reading | ' + ' | '.join(f'{GL[g]} ({int(m.sum())})' for g, m in GR) + ' |'); P('|---' * (len(GR) + 1) + '|')
for k in RD: P(f'| {k} | ' + ' | '.join(f'{int(COR[k][m].sum())} ({100 * COR[k][m].mean():.1f})' for g, m in GR) + ' |')
CMP = []
for M in (2048, 1024): CMP += [(f'P{M}', f'H{M}'), (f'HPs{M}', f'H{M}'), (f'HPf{M}', f'H{M}'), (f'U{M}', f'H{M}'), (f'HPs{M}', f'HPd{M}'), (f'HPf{M}', f'HPd{M}'), (f'P{M}', f'U{M}'), (f'H{M}', 'H8192'), (f'P{M}', 'P1')]
CMP += [('P1', 'H8192')]
CMP = [c for c in CMP if c[0] in RD and c[1] in RD]
P('\n## paired comparisons, all questions: more right (count) [95% video bootstrap]; pp; margin diff; only first / only second right')
P('| comparison | more right | pp | margin diff | only first | only second |'); P('|---|---|---|---|---|---|')
SUM = {}
for a, b in CMP:
    m = np.ones(n, bool); d = COR[a] - COR[b]; cnt = boot(d, m); pp = boot(d, m, True); md = tuple(x / 100 for x in boot(MAR[a] - MAR[b], m, True))
    P(f'| {a} − {b} | {f1(cnt, 0)} | {f1(pp)} | {f1(md, 2)} | {int(((COR[a] == 1) & (COR[b] == 0)).sum())} | {int(((COR[a] == 0) & (COR[b] == 1)).sum())} |')
    SUM[f'{a}-{b}'] = dict(count=cnt, pp=pp, groups={g: boot(d, mm) for g, mm in GR[1:]}, lens={g: boot(d, mm) for g, mm in LB})
P('\n## by group (more right, count [95%])')
P('| comparison | ' + ' | '.join(f'{GL[g]} ({int(m.sum())})' for g, m in GR[1:]) + ' |'); P('|---' * len(GR) + '|')
for a, b in CMP[:9] + CMP[9:]: P(f'| {a} − {b} | ' + ' | '.join(f1(SUM[f"{a}-{b}"]["groups"][g], 0) for g, m in GR[1:]) + ' |')
P('\n## by video length (correct counts; more right [95%])')
P('| comparison | ' + ' | '.join(f'{g} ({int(m.sum())} q, {len(set(vid[m]))} videos)' for g, m in LB) + ' |'); P('|---' * (len(LB) + 1) + '|')
for k in [x for x in RD if x != 'Hz1024']: P(f'| {k} correct | ' + ' | '.join(f'{int(COR[k][m].sum())} ({100 * COR[k][m].mean():.1f})' for g, m in LB) + ' |')
for a, b in CMP: P(f'| {a} − {b} | ' + ' | '.join(f1(SUM[f"{a}-{b}"]["lens"][g], 0) for g, m in LB) + ' |')
TT = sorted(set(task), key=lambda t: -np.sum(task == t)); SHOW = ['H8192', 'P1', 'H2048', 'U2048', 'P2048', 'HPs2048', 'HPf2048', 'H1024', 'U1024', 'P1024', 'HPs1024', 'HPf1024']
P('\n## by question type: correct counts, and P−H / HPs−H / HPf−H / U−H at each budget (count [95%])')
P('| type (n) | ' + ' | '.join(SHOW) + ' |'); P('|---' * (len(SHOW) + 1) + '|')
for t in TT:
    m = task == t; P(f'| {t} ({int(m.sum())}) | ' + ' | '.join(str(int(COR[k][m].sum())) for k in SHOW) + ' |')
for M in (2048, 1024):
    P(f'| type | P{M}−H{M} | HPs{M}−H{M} | HPf{M}−H{M} | U{M}−H{M} |'); P('|---|---|---|---|---|')
    for t in TT:
        m = task == t; P(f'| {t} | ' + ' | '.join(f1(boot(COR[a] - COR[f"H{M}"], m), 0) for a in (f'P{M}', f'HPs{M}', f'HPf{M}', f'U{M}')) + ' |')
P('\n## attention share of the last question token (mean over 8 layers x 16 heads)')
P('| reading | detail | recent | coarse | evidence fine | evidence coarse |'); P('|---|---|---|---|---|---|')
for k in [x for x in BASE if x != 'Hz1024']:
    A = np.array([[r['R'][k]['sh'][str(li)] for li in sorted(map(int, r['R'][k]['sh']))] for r in rows]); P(f'| {k} | ' + ' | '.join(f'{x:.4f}' for x in A.mean((0, 1, 3))) + ' |')
with open(f'{OUT}_perq.csv', 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['id', 'video', 'task', 'gt', 'group', 'nC'] + [f'c_{k}' for k in RD] + [f'm_{k}' for k in RD])
    for i, r in enumerate(rows): w.writerow([r['id'], r['video'], r['task'], r['gt'], grp[i], r['nC']] + [int(COR[k][i]) for k in RD] + [round(float(MAR[k][i]), 4) for k in RD])
json.dump(dict(n=n, acc={k: float(COR[k].mean()) for k in RD}, cmp={k: {'count': list(v['count']), 'pp': list(v['pp'])} for k, v in SUM.items()}, gpu_sec=sum(v['sec_total'] for v in vrows)),
          open(f'{OUT}_summary.json', 'w'), indent=1, default=float)
open(f'{OUT}_out.txt', 'w').write('\n'.join(out) + '\n')
