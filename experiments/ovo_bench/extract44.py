"""ovo-44 extraction: results/r44/v_*.jsonl + npz -> long table (question x condition).
Shares: attention of the answer suffix (mean over its tokens) at the 8 evidence heads (as extract15) and at all heads of layers
15/19/23, on segments 0 prefix, 1 added units, 2 clip non-evidence, 3 evidence, 4 suffix.
Residual: per layer in (15,19,23,27,31), coefficient of (res_X - res_Q) on the evidence direction d = res_C - res_O of the same
question, and on the direction of another question of the same video (control)."""
import json, glob, csv, sys, os, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r44'
FULL = [3, 7, 11, 15, 19, 23, 27, 31]; HEADS = [(15, 1), (15, 6), (15, 8), (15, 11), (15, 15), (19, 2), (19, 11), (19, 14)]
HI = [(FULL.index(l), h) for l, h in HEADS]; MID = [FULL.index(l) for l in (15, 19, 23)]; RESL = [15, 19, 23, 27, 31]
rows, meta = [], []
for f in sorted(glob.glob(f'{D}/v_*.jsonl')):
    for l in open(f):
        r = json.loads(l); (meta if r.get('meta') else rows).append(r)
byv = {}
for r in rows: byv.setdefault(r['video'], []).append(r['id'])
RES = {}
for r in rows:
    z = np.load(f"{D}/npz/{r['id']}.npz"); RES[r['id']] = (list(z['cond']), z['res'].astype(np.float32), list(z['amcond']), z['am'].astype(np.float64))
out = open(f'{D}/long44.csv', 'w'); w = csv.writer(out)
hdr = ['id', 'video', 'grp', 'match', 'gt', 'nC', 'clen', 'evlen', 'npick', 'cond', 'type', 'k'] + [f'lg{i}' for i in range(4)] + [f'lgR{i}' for i in range(4)]
hdr += [f'h_{s}' for s in ('pre', 'add', 'cne', 'ev', 'suf')] + [f'm_{s}' for s in ('pre', 'add', 'cne', 'ev', 'suf')]
hdr += [f'rc{L}' for L in RESL] + [f'rx{L}' for L in RESL]
w.writerow(hdr)
for r in rows:
    i = r['id']; cn, res, amc, am = RES[i]; ci = {c: j for j, c in enumerate(cn)}
    dirs = res[ci['C']] - res[ci['O']]; q = res[ci['Q']]
    oth = [j for j in byv[r['video']] if j != i]
    if oth:
        cn2, res2, _, _ = RES[oth[0]]; c2 = {c: j for j, c in enumerate(cn2)}; dx = res2[c2['C']] - res2[c2['O']]
    else: dx = None
    for c in cn:
        typ, k = ('clip', 0) if c == 'C' else ('otherclip', 0) if c == 'O' else ('question', -1) if c == 'Q' else \
                 ('same_inorder', 16) if c == 'same16io' else (c.rstrip('0123456789'), int(c[len(c.rstrip('0123456789')):]))
        cd = r['cond'][c]; v = [i, r['video'], r['grp'], r.get('match'), r['gt'], r['nC'], r['ks'][1] - r['ks'][0] + 1, r['evk'][1] - r['evk'][0] + 1, r['npick'], c, typ, k]
        v += cd['lg'] + cd['lgR']
        if c in amc:
            A = am[amc.index(c)]
            v += [float(np.mean([A[a, b, s] for a, b in HI])) for s in range(5)]
            v += [float(np.mean([A[a, b, s] for a in MID for b in range(A.shape[1])])) for s in range(5)]
        else: v += [''] * 10
        x = res[ci[c]] - q
        v += [float((x[L] * dirs[L]).sum() / max((dirs[L] ** 2).sum(), 1e-9)) for L in range(len(RESL))]
        v += [float((x[L] * dx[L]).sum() / max((dx[L] ** 2).sum(), 1e-9)) if dx is not None else '' for L in range(len(RESL))]
        w.writerow(v)
out.close()
json.dump(meta, open(f'{D}/meta44.json', 'w'))
print('questions', len(rows), 'videos', len(byv), 'rows', len(rows) * len(RES[rows[0]['id']][0]) if rows else 0)

