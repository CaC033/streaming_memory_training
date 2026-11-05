"""ovo-68 analysis. usage: python an68.py <dir with v/*.jsonl> <r65 dir (an65_perq.csv, v/)> <out prefix>
Prints summary tables; writes <out>_perq.csv and <out>_summary.json. Bootstrap: 2000 resamples of videos (seed 0)."""
import sys, json, glob, csv, numpy as np
D, R65, OUT = sys.argv[1:4]
rows, vrows = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vrows).append(r)
rows.sort(key=lambda r: r['id'])
G = {int(r['id']): r for r in csv.DictReader(open(f'{R65}/an65_perq.csv'))}
S65 = {}
for f in glob.glob(f'{R65}/v/*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['kind'] == 'q': S65[r['id']] = r['R']['S3']['lg']
RD = [k for k in ['S1', 'C0', 'C1', 'C2', 'C3', 'C4', 'D6', 'C1z', 'C1m'] if k in rows[0]['R']]
NAME = {'S1': 'S1 store A (reference)', 'C0': 'C0 per-head, 8192 detail', 'C1': 'C1 + own coarse 2048', 'C2': 'C2 + other-video coarse 2048',
        'C3': 'C3 + main-stream tokens every 8 s (coverage only) 2048', 'C4': 'C4 + own coarse 1024', 'D6': 'D6 = C1 detail only, no coarse (diagnostic)',
        'C1z': 'C1 pipeline, coarse budget 0 (smoke)', 'C1m': 'C1 with coarse masked (smoke)'}
n = len(rows); vid = np.array([r['video'] for r in rows]); uv = sorted(set(vid)); vi = np.array([uv.index(v) for v in vid])
gt = np.array([r['gt'] for r in rows]); task = np.array([r['task'] for r in rows])
LG = {k: np.array([r['R'][k]['lg'] for r in rows]) for k in RD}
COR = {k: (LG[k].argmax(1) == gt).astype(int) for k in RD}
def marg(lg): m = lg.copy(); g = lg[np.arange(n), gt]; m[np.arange(n), gt] = -1e9; return g - m.max(1)
MAR = {k: marg(LG[k]) for k in RD}
grp = np.array(['strict' if G[r['id']]['strict'] == 'True' else 'reverse' if G[r['id']]['reverse'] == 'True' else 'bothright' if G[r['id']]['bothright'] == 'True' else 'other' for r in rows])
GR = [('all', np.ones(n, bool)), ('strict', grp == 'strict'), ('reverse', grp == 'reverse'), ('bothright', grp == 'bothright'), ('other', grp == 'other')]
GL = {'all': 'all', 'strict': 'full KV right, A wrong (ovo-54)', 'reverse': 'A right, full KV wrong', 'bothright': 'both right', 'other': 'both wrong / rest'}
rng = np.random.default_rng(0); NB = 2000; BI = rng.integers(0, len(uv), (NB, len(uv)))
W = np.stack([np.bincount(b, minlength=len(uv)) for b in BI])            # (NB, nV) video weights
def boot(x, m, mean=False):
    x = np.asarray(x, float) * m; s = np.bincount(vi, weights=x, minlength=len(uv)); c = np.bincount(vi, weights=m.astype(float), minlength=len(uv))
    if not mean: pt = s.sum(); bs = W @ s
    else: pt = 100 * s.sum() / c.sum(); bs = 100 * (W @ s) / np.maximum(W @ c, 1)
    lo, hi = np.percentile(bs, [2.5, 97.5]); return pt, lo, hi
f1 = lambda t, d=1: f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]'
out = []; P = lambda *a: (out.append(' '.join(str(x) for x in a)), print(' '.join(str(x) for x in a)))
P('# ovo-68 analysis'); P('questions', n, 'videos', len(uv), 'readings', RD); P('groups', {g: int(m.sum()) for g, m in GR})
# validity
c0 = [i for i, r in enumerate(rows) if r['id'] in S65]
d65 = np.array([np.abs(np.array(S65[rows[i]['id']]) - LG['C0'][i]).max() for i in c0]); a65 = np.mean([int(np.argmax(S65[rows[i]['id']])) == LG['C0'][i].argmax() for i in c0])
P('C0 vs ovo-65 S3: answer agreement %.4f (n %d), exact-zero logit share %.3f, median max|dlogit| %.4f' % (a65, len(c0), np.mean(d65 == 0), np.median(d65)))
for a, b in (('C1z', 'C0'), ('C1m', 'D6')):
    if a in RD: P(f'{a} vs {b}: max|dlogit| over questions %.4f, answer agreement %.3f' % (np.abs(LG[a] - LG[b]).max(), np.mean(LG[a].argmax(1) == LG[b].argmax(1))))
for v in vrows:
    I = v['info']; cs = v['cell_stream']
    P('video', v['video'], 'nC', v['nC'], 'coarse own frames/stride/ntok', (I['own']['nframes'], I['own']['stride'], I['own']['ntok']), 'own1024', (I['own2']['nframes'], I['own2']['stride']),
      'C3', (I['C3']['nframes'], I['C3']['stride']), 'other src', I['oth']['src'], I['oth']['src_nC'], 'short_end', {k: x['short_end'] for k, x in cs.items()}, 'deficit', {k: x['deficit'] for k, x in cs.items()}, 'sec', v['sec_total'])
# main table
P('\n## correct count per reading and question group (accuracy %)')
P('| reading | ' + ' | '.join(f'{GL[g]} ({int(m.sum())})' for g, m in GR) + ' |'); P('|---' * (len(GR) + 1) + '|')
for k in RD: P(f'| {NAME[k]} | ' + ' | '.join(f'{int(COR[k][m].sum())} ({100 * COR[k][m].mean():.1f})' for g, m in GR) + ' |')
CMP = [('C1', 'C0'), ('C1', 'C2'), ('C1', 'C3'), ('C4', 'C0'), ('C1', 'C4'), ('C3', 'C0'), ('C2', 'C0'), ('D6', 'C0'), ('C1', 'D6'), ('C0', 'S1')]
CMP = [c for c in CMP if c[0] in RD and c[1] in RD]
P('\n## paired comparisons, all 314: more questions right [95% video bootstrap]; accuracy pp; mean margin diff; only-A / only-B right')
P('| comparison | more right (count) | accuracy pp | margin diff | only first right | only second right |'); P('|---|---|---|---|---|---|')
SUM = {}
for a, b in CMP:
    m = np.ones(n, bool); d = COR[a] - COR[b]
    cnt = boot(d, m); pp = boot(d, m, True); md = boot(MAR[a] - MAR[b], m, True); md = tuple(x / 100 for x in md)
    P(f'| {a} − {b} | {f1(cnt, 0)} | {f1(pp)} | {f1(md, 2)} | {int(((COR[a] == 1) & (COR[b] == 0)).sum())} | {int(((COR[a] == 0) & (COR[b] == 1)).sum())} |')
    SUM[f'{a}-{b}'] = dict(count=cnt, pp=pp, margin=md)
P('\n## paired comparisons by question group (more right, count [95%])')
P('| comparison | ' + ' | '.join(f'{GL[g]} ({int(m.sum())})' for g, m in GR[1:]) + ' |'); P('|---' * len(GR) + '|')
for a, b in CMP:
    P(f'| {a} − {b} | ' + ' | '.join(f1(boot(COR[a] - COR[b], m), 0) for g, m in GR[1:]) + ' |')
    SUM[f'{a}-{b}']['groups'] = {g: boot(COR[a] - COR[b], m) for g, m in GR[1:]}
TT = sorted(set(task), key=lambda t: -np.sum(task == t))
P('\n## by question type: correct counts, and differences (count)')
P('| type (n) | ' + ' | '.join(RD[:7]) + ' | C1−C0 | C1−C2 | C1−C3 | C4−C0 |'); P('|---' * (len(RD[:7]) + 5) + '|')
for t in TT:
    m = task == t
    P(f'| {t} ({int(m.sum())}) | ' + ' | '.join(str(int(COR[k][m].sum())) for k in RD[:7]) + ' | ' + ' | '.join(f1(boot(COR[a] - COR[b], m), 0) for a, b in [('C1', 'C0'), ('C1', 'C2'), ('C1', 'C3'), ('C4', 'C0')]) + ' |')
# attention shares
P('\n## attention share of the last question token (mean over 8 layers x 16 query heads; all questions)')
P('| reading | detail | recent window | coarse | evidence (fine) | evidence (coarse) |'); P('|---|---|---|---|---|---|')
SH = {}
for k in RD:
    A = np.array([[r['R'][k]['sh'][str(li)] for li in sorted(map(int, r['R'][k]['sh']))] for r in rows])   # (n, 8, 5, 16)
    SH[k] = A; mm = A.mean((0, 1, 3))
    P(f'| {k} | ' + ' | '.join(f'{x:.4f}' for x in mm) + ' |')
P('\n## coarse share per full-attention layer (3..31), mean over heads and questions')
for k in [x for x in ('C1', 'C2', 'C3', 'C4') if x in RD]: P(k, [round(float(x), 4) for x in SH[k][:, :, 2, :].mean((0, 2))])
P('max single (question, layer) head-mean coarse share:', {k: round(float(SH[k][:, :, 2, :].mean(2).max()), 4) for k in ('C1', 'C2', 'C3', 'C4') if k in RD})
for g in ('strict', 'reverse'):
    m = grp == g; P(f'coarse share on {g}:', {k: round(float(SH[k][m][:, :, 2, :].mean()), 4) for k in ('C1', 'C2', 'C3') if k in RD}, 'evidence-in-coarse share:', {k: round(float(SH[k][m][:, :, 4, :].mean()), 5) for k in ('C1', 'C2', 'C3') if k in RD})
# per-question csv
with open(f'{OUT}_perq.csv', 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['id', 'video', 'task', 'gt', 'group'] + [f'c_{k}' for k in RD] + [f'm_{k}' for k in RD] + [f'shcoarse_{k}' for k in RD])
    for i, r in enumerate(rows): w.writerow([r['id'], r['video'], r['task'], r['gt'], grp[i]] + [int(COR[k][i]) for k in RD] + [round(float(MAR[k][i]), 4) for k in RD] + [round(float(SH[k][i, :, 2].mean()), 5) for k in RD])
json.dump(dict(n=n, acc={k: float(COR[k].mean()) for k in RD}, cmp={k: {kk: (list(vv) if not isinstance(vv, dict) else {g: list(x) for g, x in vv.items()}) for kk, vv in v.items()} for k, v in SUM.items()},
               gpu_sec=sum(v['sec_total'] for v in vrows)), open(f'{OUT}_summary.json', 'w'), indent=1, default=float)
open(f'{OUT}_out.txt', 'w').write('\n'.join(out) + '\n')
