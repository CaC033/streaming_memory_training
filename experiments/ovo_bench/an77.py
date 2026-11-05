"""ovo-77 analysis. usage: python an77.py <r77 dir> <r75 dir> <r65 dir (an65_perq.csv)> <out prefix>
Budgets 8192/2048/1024 from ovo-75 (8192: H8192 and P1), 512/256 from ovo-77. HPf = log-softmax(HPd) + log-softmax(HPc).
Extra answer information of B given A (nats/question): conditional-logit model over the 4 options with features = option log-softmax of each
source plus 3 option-position biases; A-only vs A+B, fitted on 4/5 of the videos, scored on the held-out fifth (5 video folds, seed 0);
gain = held-out NLL(A) - NLL(A+B) per question, mean with 95% video bootstrap (2000). Shuffled control: B's score vectors permuted among the
questions of the same video (seed 0)."""
import sys, json, glob, csv, numpy as np
from scipy.optimize import minimize
D77, D75, R65, OUT = sys.argv[1:5]
def load(D):
    rows, vrows = {}, []
    for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
        for l in open(f):
            r = json.loads(l)
            if r['kind'] == 'q': rows[r['id']] = r
            else: vrows.append(r)
    return rows, vrows
A77, V77 = load(D77); A75, V75 = load(D75)
ids = sorted(A77); assert set(ids) == set(A75), (len(ids), len(A75))
G = {int(r['id']): r for r in csv.DictReader(open(f'{R65}/an65_perq.csv'))}
n = len(ids); gt = np.array([A77[i]['gt'] for i in ids]); vid = np.array([A77[i]['video'] for i in ids]); task = np.array([A77[i]['task'] for i in ids])
nC = np.array([A77[i]['nC'] for i in ids]); uv = sorted(set(vid)); vi = np.array([uv.index(v) for v in vid])
LG = {}
for k in A75[ids[0]]['R']: LG[k if k != 'P1' else 'P8192'] = np.array([A75[i]['R'][k]['lg'] for i in ids], float)
for k in A77[ids[0]]['R']: LG[k] = np.array([A77[i]['R'][k]['lg'] for i in ids], float)
def ls(x): m = x.max(1, keepdims=True); return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
BUD = [8192, 2048, 1024, 512, 256]
for M in BUD[1:]: LG[f'HPf{M}'] = ls(LG[f'HPd{M}']) + ls(LG[f'HPc{M}'])
COR = {k: (LG[k].argmax(1) == gt).astype(int) for k in LG}
grp = np.array(['strict' if G[i]['strict'] == 'True' else 'reverse' if G[i]['reverse'] == 'True' else 'bothright' if G[i]['bothright'] == 'True' else 'other' for i in ids])
GR = [('strict', 'full KV right, bounded wrong'), ('reverse', 'bounded right, full KV wrong'), ('bothright', 'both right'), ('other', 'rest')]
rng = np.random.default_rng(0); NB = 2000; BI = rng.integers(0, len(uv), (NB, len(uv))); W = np.stack([np.bincount(b, minlength=len(uv)) for b in BI])
def boot(x, m=None, mean=False):
    m = np.ones(n, bool) if m is None else m; x = np.asarray(x, float) * m
    s = np.bincount(vi, weights=x, minlength=len(uv)); c = np.bincount(vi, weights=m.astype(float), minlength=len(uv))
    if not mean: pt = s.sum(); bs = W @ s
    else: pt = s.sum() / max(c.sum(), 1); bs = (W @ s) / np.maximum(W @ c, 1)
    lo, hi = np.percentile(bs, [2.5, 97.5]); return pt, lo, hi
f1 = lambda t, d=0: f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]'
out = []; P = lambda *a: (out.append(' '.join(str(x) for x in a)), print(' '.join(str(x) for x in a)))
P('# ovo-77 analysis (with ovo-75 budgets)'); P('questions', n, 'videos', len(uv))
if 'Hz256' in LG: P('smoke-style check Hz256 vs H256 max|dlogit| %.4f' % np.abs(LG['Hz256'] - LG['H256']).max())
# bytes for 512/256
P('\n## bytes per video (MB, mean) and ratio to H of the same budget; entries at end (512/256 from this run)')
def by(v, k):
    E = v['entries']; B = v['bytes']; kv = B['kv_entry']; ml = B['main_lin']; sl = B['slow_lin']; M = k.lstrip('HPdcsf')
    if k[:3] in ('HPf', 'HPs'): return (E[f'HP{M}']['n_entries_end'] + E[f'HPc{M}']['pool']) * kv + ml + sl
    if k[:3] == 'HPd': return E[f'HP{M}']['n_entries_end'] * kv + ml
    if k[:3] == 'HPc' or k[0] == 'P': e = E[k]; return (e['prefix'] + e['pool']) * kv + sl
    return E[k]['n_entries_end'] * kv + ml
for M in (512, 256):
    for k in (f'H{M}', f'P{M}', f'HPd{M}', f'HPc{M}', f'HPs{M}'):
        b = np.array([by(v, k) for v in V77]); r0 = np.array([by(v, f'H{M}') for v in V77])
        P(f'{k}: {b.mean() / 1e6:.1f} MB, ratio {np.mean(b / r0):.3f}')
    P(f'  H{M} old entries per cell at end (median) {np.median([v["entries"][f"H{M}"]["nold"] for v in V77]):.0f}; recent entries {np.median([v["entries"][f"H{M}"]["nrec"] for v in V77]):.0f}; HP{M} old {np.median([v["entries"][f"HP{M}"]["nold"] for v in V77]):.0f}',
      f'; P{M} pool frames {min(v["info"][f"P{M}"]["nframes"] for v in V77)}-{max(v["info"][f"P{M}"]["nframes"] for v in V77)}; HPc{M} pool frames {min(v["info"][f"HPc{M}"]["nframes"] for v in V77)}-{max(v["info"][f"HPc{M}"]["nframes"] for v in V77)}')
# 1. accuracy table
P('\n## 1. correct count (accuracy %) by budget')
P('| condition | ' + ' | '.join(str(M) for M in BUD) + ' |'); P('|---' * (len(BUD) + 1) + '|')
for nm, pre in (('per-head detail', 'H'), ('coarse only', 'P'), ('half detail alone', 'HPd'), ('half coarse alone', 'HPc'), ('half+half one softmax', 'HPs'), ('half+half scores added', 'HPf')):
    P(f'| {nm} | ' + ' | '.join(f'{COR[pre + str(M)].sum()} ({100 * COR[pre + str(M)].mean():.1f})' if pre + str(M) in COR else '—' for M in BUD) + ' |')
P('\n## paired differences, more right (count) [95% video bootstrap]')
P('| comparison | ' + ' | '.join(str(M) for M in BUD) + ' |'); P('|---' * (len(BUD) + 1) + '|')
for nm, a in (('coarse only − detail', 'P'), ('half+half one softmax − detail', 'HPs'), ('half+half scores added − detail', 'HPf'), ('half+half one softmax − half detail alone', 'HPs|HPd')):
    cells = []
    for M in BUD:
        x, y = (a.split('|')[0] + str(M), a.split('|')[1] + str(M)) if '|' in a else (a + str(M), f'H{M}')
        cells.append(f1(boot(COR[x] - COR[y])) if x in COR and y in COR else '—')
    P(f'| {nm} | ' + ' | '.join(cells) + ' |')
P('\n## by question group, 512 and 256 (more right, count [95%])')
P('| comparison | ' + ' | '.join(f'{g2} ({int((grp == g).sum())})' for g, g2 in GR) + ' |'); P('|---' * (len(GR) + 1) + '|')
for M in (512, 256):
    for a in ('P', 'HPs', 'HPf'): P(f'| {a}{M} − H{M} | ' + ' | '.join(f1(boot(COR[f"{a}{M}"] - COR[f"H{M}"], grp == g)) for g, _ in GR) + ' |')
# 2. overlap
P('\n## 2. per-question overlap, detail vs coarse only (both right / only coarse / only detail / both wrong); reference: only the smaller detail budget right vs the next larger')
for j, M in enumerate(BUD):
    h, p = COR[f'H{M}'], COR[f'P{M}']; ref = f'; only H{M} right vs H{BUD[j - 1]}: {int(((h == 1) & (COR[f"H{BUD[j - 1]}"] == 0)).sum())}' if j else ''
    P(f'{M}: {int(((h == 1) & (p == 1)).sum())} / {int(((h == 0) & (p == 1)).sum())} / {int(((h == 1) & (p == 0)).sum())} / {int(((h == 0) & (p == 0)).sum())} (union {int(((h == 1) | (p == 1)).sum())}){ref}')
# 3. information
fold = {v: f for f, vs in enumerate(np.array_split(np.random.default_rng(0).permutation(uv), 5)) for v in vs}; fo = np.array([fold[v] for v in vid])
def nll(w, X, y):
    z = np.einsum('nok,k->no', X, w[:X.shape[2]]); z[:, 1:] += w[X.shape[2]:]
    z = z - z.max(1, keepdims=True); lp = z - np.log(np.exp(z).sum(1, keepdims=True)); return -lp[np.arange(len(y)), y]
def heldout(feats):
    X = np.stack([ls(f) for f in feats], 2); outl = np.zeros(n)
    for f in range(5):
        tr, te = fo != f, fo == f
        w = minimize(lambda w: nll(w, X[tr], gt[tr]).mean(), np.r_[np.ones(len(feats)), np.zeros(3)], method='L-BFGS-B').x
        outl[te] = nll(w, X[te], gt[te])
    return outl
def shuf(x):
    y = x.copy(); r = np.random.default_rng(0)
    for v in uv:
        ii = np.where(vid == v)[0]; y[ii] = x[r.permutation(ii)]
    return y
P('\n## 3. extra answer information (nats/question, held-out by video, 95% video bootstrap)')
P('| budget | coarse given detail | shuffled coarse given detail | detail given coarse | validity: detail of next larger budget given detail |'); P('|---|---|---|---|---|')
INFO = {}
for j, M in enumerate(BUD):
    h, p = LG[f'H{M}'], LG[f'P{M}']; base_h = heldout([h]); base_p = heldout([p])
    g1 = boot(base_h - heldout([h, p]), mean=True); g2 = boot(base_h - heldout([h, shuf(p)]), mean=True); g3 = boot(base_p - heldout([p, h]), mean=True)
    g4 = boot(base_h - heldout([h, LG[f'H{BUD[j - 1]}']]), mean=True) if j else None
    INFO[M] = dict(cg=g1, shuf=g2, dg=g3, valid=g4)
    P(f'| {M} | {f1(g1, 3)} | {f1(g2, 3)} | {f1(g3, 3)} | ' + (f1(g4, 3) + f' (H{BUD[j - 1]})' if g4 else '—') + ' |')
# 4. evidence coverage (512/256 direct counts)
P('\n## 4. evidence coverage (this run; counts of questions)')
for M in (512, 256):
    ef = lambda k: int(sum(A77[i]['R'][k]['ev_fine'] > 0 for i in ids)); ec = lambda k: int(sum(A77[i]['R'][k]['ev_coarse_frames'] > 0 for i in ids))
    P(f'{M}: detail store keeps >=1 evidence token: H {ef(f"H{M}")} / {n}, half detail {ef(f"HPd{M}")} / {n}; coarse pool has >=1 evidence frame: coarse only {ec(f"P{M}")} / {n}, half coarse {ec(f"HPc{M}")} / {n}')
    P(f'   median evidence tokens kept in H{M} (questions with any): {np.median([A77[i]["R"][f"H{M}"]["ev_fine"] for i in ids if A77[i]["R"][f"H{M}"]["ev_fine"] > 0]):.0f}')
# 5. video length thirds
order = sorted(uv, key=lambda v: nC[vid == v][0]); th = {v: t for t, vs in enumerate(np.array_split(np.array(order), 3)) for v in vs}; tq = np.array([th[v] for v in vid])
P('\n## 5. by video length thirds: detail − coarse only (count [95%]); correct counts detail / coarse')
labs = []
for t in range(3):
    m = tq == t; mins = nC[m] / 60; labs.append(f'{mins.min():.0f}-{mins.max():.0f} min ({len(set(vid[m]))} videos, {int(m.sum())} q)')
P('| budget | ' + ' | '.join(labs) + ' |'); P('|---' * 4 + '|')
for M in BUD:
    P(f'| {M} | ' + ' | '.join(f'{f1(boot(COR[f"H{M}"] - COR[f"P{M}"], tq == t))} ({COR[f"H{M}"][tq == t].sum()} / {COR[f"P{M}"][tq == t].sum()})' for t in range(3)) + ' |')
TT = sorted(set(task), key=lambda t: -np.sum(task == t))
P('\n## by question type, 512 / 256: correct counts detail / coarse only / half+half one softmax')
for t in TT:
    m = task == t; P(f'{t} ({int(m.sum())}): ' + ' ; '.join(f'{M}: {COR[f"H{M}"][m].sum()} / {COR[f"P{M}"][m].sum()} / {COR[f"HPs{M}"][m].sum()}' for M in (512, 256)))
P('\n## attention share of the last question token, 512/256 (detail, recent, coarse, evidence fine, evidence coarse)')
for M in (512, 256):
    for k in (f'H{M}', f'P{M}', f'HPd{M}', f'HPc{M}', f'HPs{M}'):
        A = np.array([[A77[i]['R'][k]['sh'][str(li)] for li in sorted(map(int, A77[i]['R'][k]['sh']))] for i in ids]); P(k, [round(float(x), 4) for x in A.mean((0, 1, 3))])
with open(f'{OUT}_perq.csv', 'w', newline='') as fo_:
    ks = sorted(COR); w = csv.writer(fo_); w.writerow(['id', 'video', 'task', 'gt', 'group', 'nC'] + [f'c_{k}' for k in ks])
    for j, i in enumerate(ids): w.writerow([i, vid[j], task[j], gt[j], grp[j], nC[j]] + [int(COR[k][j]) for k in ks])
json.dump(dict(n=n, acc={k: float(COR[k].mean()) for k in COR}, info={M: {k: (list(x) if x else None) for k, x in d.items()} for M, d in INFO.items()}, gpu_sec=sum(v['sec_total'] for v in V77)),
          open(f'{OUT}_summary.json', 'w'), indent=1, default=float)
open(f'{OUT}_out.txt', 'w').write('\n'.join(out) + '\n')
