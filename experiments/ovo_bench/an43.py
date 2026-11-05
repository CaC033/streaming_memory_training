"""ovo-43 statistics: probe accuracy per group / probe / layer / condition with video-clustered bootstrap (2,000, seed 0),
paired contrasts own clip - other-video, own clip - shuffled labels, own clip - question only; 95% percentile CI and a
Bonferroni-corrected normal CI (z = inv_cdf(1 - 0.05/196) = 3.475). Also logit-lens readout (correct option leads at each layer) per group."""
import json, glob, csv, numpy as np, sys
from collections import defaultdict
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r43'; OD = f'{B}/analysis43'
rows = {}
for f in sorted(glob.glob(f'{R}/p*.jsonl')):
    for l in open(f):
        x = json.loads(l); rows.setdefault(x['id'], x)
ids = sorted(rows); idx = {i: j for j, i in enumerate(ids)}; n = len(ids)
vid = np.array([rows[i]['video'] for i in ids]); uv, vi = np.unique(vid, return_inverse=True)
gt = np.array([rows[i]['gt'] for i in ids])
cC = np.array([int(np.argmax(rows[i]['lgC']) == rows[i]['gt']) for i in ids]); cO = np.array([int(np.argmax(rows[i]['lgO']) == rows[i]['gt']) for i in ids])
cQ = np.array([int(np.argmax(rows[i]['lgQ']) == rows[i]['gt']) for i in ids]); grp = np.array([rows[i]['grp'] for i in ids])
G = {'D2_wrong': (grp == 'D2') & (cC == 0), 'D2_all': grp == 'D2', 'right_right': (grp == 'right') & (cC == 1), 'right_all': grp == 'right'}
rng = np.random.default_rng(0); NB = 2000; BW = np.stack([np.bincount(rng.integers(0, len(uv), len(uv)), minlength=len(uv)) for _ in range(NB)]).astype(float)
from statistics import NormalDist
ZB = NormalDist().inv_cdf(1 - 0.05 / 196)   # two-sided Bonferroni over 98 probe-layer tests (= 3.475)
def boot(val, m):
    """val: per-question values (n,), m: mask -> (mean, lo95, hi95, lo_corr, hi_corr)"""
    s = np.bincount(vi[m], weights=val[m], minlength=len(uv)); c = np.bincount(vi[m], minlength=len(uv)).astype(float)
    bs = (BW @ s) / np.maximum(BW @ c, 1); mu = s.sum() / c.sum(); sd = bs.std()
    return mu, np.percentile(bs, 2.5), np.percentile(bs, 97.5), mu - ZB * sd, mu + ZB * sd
out = []
print('groups', {g: int(m.sum()) for g, m in G.items()}, 'videos', len(uv), flush=True)
for g, m in G.items():
    for nm, v in [('final_C', cC), ('final_O', cO), ('final_Q', cQ)]:
        mu, lo, hi, l2, h2 = boot(v.astype(float), m); out.append(dict(group=g, probe='final_answer', layer=-1, stat=nm, n=int(m.sum()), mean=mu, lo=lo, hi=hi, lo_corr=l2, hi_corr=h2))
    for cond in ['C', 'O']:
        lens = np.array([rows[i]['lens' + cond] for i in ids])   # (n, NL, 4)
        ok = (lens.argmax(-1) == gt[:, None]).astype(float)
        for L in range(ok.shape[1]):
            mu, lo, hi, l2, h2 = boot(ok[:, L], m); out.append(dict(group=g, probe='logit_lens', layer=L, stat='acc_' + cond, n=int(m.sum()), mean=mu, lo=lo, hi=hi, lo_corr=l2, hi_corr=h2))
OK = defaultdict(lambda: np.full(n, np.nan))
for r in csv.DictReader(open(f'{OD}/oof43.csv')):
    OK[(r['probe'], int(r['layer']), r['cond'])][idx[int(r['id'])]] = float(r['ok'])
keys = sorted({(p, L) for p, L, c in OK})
for p, L in keys:
    have = {c for pp, LL, c in OK if pp == p and LL == L}; V = {c: OK[(p, L, c)] for c in have}
    if {'S0', 'S1', 'S2'} <= have: V['S'] = (V['S0'] + V['S1'] + V['S2']) / 3
    stats = [('acc_' + c, V[c]) for c in ['C', 'O', 'Q', 'S'] if c in V]
    if 'O' in V: stats.append(('C_minus_O', V['C'] - V['O']))
    if 'S' in V: stats.append(('C_minus_S', V['C'] - V['S']))
    if 'Q' in V: stats.append(('C_minus_Q', V['C'] - V['Q']))
    for g, m in G.items():
        for nm, v in stats:
            mu, lo, hi, l2, h2 = boot(v, m); out.append(dict(group=g, probe=p, layer=L, stat=nm, n=int(m.sum()), mean=mu, lo=lo, hi=hi, lo_corr=l2, hi_corr=h2))
with open(f'{OD}/summary43.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader()
    for r in out: w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
# decision per pre-registration
dec = {}
for g in G:
    hit95, hitc = [], []
    for p in ['ans', 'vis', 'optctx']:
        Ls = sorted({r['layer'] for r in out if r['probe'] == p})
        def get(L, s): return next(r for r in out if r['group'] == g and r['probe'] == p and r['layer'] == L and r['stat'] == s)
        ok95 = [L for L in Ls if get(L, 'C_minus_O')['lo'] > 0 and get(L, 'C_minus_S')['lo'] > 0]
        okc = [L for L in Ls if get(L, 'C_minus_O')['lo_corr'] > 0 and get(L, 'C_minus_S')['lo_corr'] > 0]
        adj = [L for L in ok95 if L + 1 in ok95]
        hit95.append((p, ok95, adj)); hitc.append((p, okc))
    dec[g] = dict(uncorrected_95=hit95, bonferroni=hitc)
json.dump(dec, open(f'{OD}/decision43.json', 'w'), indent=1); print(json.dumps(dec), flush=True)
# per-question table (final answers + probe correctness at every 4th layer, own / other / shuffled)
cols = [(p, L, c) for p in ['ans', 'vis', 'optctx'] for L in range(0, 33, 4) for c in ['C', 'O', 'S0'] if (p, L, c) in OK]
with open(f'{OD}/perq43.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['id', 'video', 'grp', 'kind', 'gt', 'pred_C', 'pred_O', 'pred_Q', 'evk_len'] + [f'{p}_L{L}_{c}' for p, L, c in cols])
    for i in ids:
        r = rows[i]; j = idx[i]
        w.writerow([i, r['video'], r['grp'], r['kind'], r['gt'], int(np.argmax(r['lgC'])), int(np.argmax(r['lgO'])), int(np.argmax(r['lgQ'])), r['evk'][1] - r['evk'][0] + 1] +
                   [('' if np.isnan(OK[k][j]) else int(OK[k][j])) for k in cols])
print('ALL_DONE', len(out), flush=True)
