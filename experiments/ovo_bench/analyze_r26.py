# ovo-26: does 20-min later use separate evidence tokens better than the frozen 9-s score? (zero GPU; prereg reports/_26_PREREG_longhorizon_use_evidence.md)
import torch, json, numpy as np, sys, os, collections
from scipy.stats import rankdata
OUT = sys.argv[1] if len(sys.argv) > 1 else 'results/r26'
os.makedirs(OUT, exist_ok=True)
vids = [l.strip() for l in open('data/lvb_unfreeze_logvids.txt') if l.strip()]
THR = float(os.environ.get('EVMAX', '120'))
ev = collections.defaultdict(list)
for l in open('data/lvb_full_stream.jsonl'):
    x = json.loads(l)
    if x.get('ev_a') is None or x.get('ev_b') is None: continue
    a, b = sorted([float(x['ev_a']), float(x['ev_b'])])
    if b - a <= THR: ev[x['video_rel']].append((a, b))
def auroc(s, y, w=None):
    y = y.astype(bool)
    if w is None:
        n1, n0 = y.sum(), (~y).sum()
        if n1 == 0 or n0 == 0: return np.nan
        r = rankdata(s); return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    o = np.argsort(s, kind='mergesort'); s, y, w = s[o], y[o], w[o]
    # weighted AUROC with ties: P(s1 > s0) + 0.5 P(s1 == s0)
    _, inv = np.unique(s, return_inverse=True)
    w1 = np.bincount(inv, weights=w * y); w0 = np.bincount(inv, weights=w * (~y))
    c0 = np.cumsum(w0) - w0
    return float(((w1 * c0).sum() + 0.5 * (w1 * w0).sum()) / (w1.sum() * w0.sum()))
def top_hit(s, y, q=0.2):
    k = max(1, int(round(q * len(s)))); o = np.argsort(-s, kind='mergesort')[:k]; return y[o].mean() / max(y.mean(), 1e-9) * q, y[o].mean()
rows = []
for v in vids:
    d = torch.load(f'results/lvb_unfreeze/log/{v}.pt', map_location='cpu', weights_only=False)
    nC = d['nC']; sp = ev.get(v, [])
    def lab(chk): return np.array([any(a - 1e-6 <= c <= b + 1e-6 for a, b in sp) for c in chk])
    def dist(chk): return np.array([min([0.0 if a <= c <= b else min(abs(c - a), abs(c - b)) for a, b in sp] or [np.inf]) for c in chk])
    out = dict(video=v, nC=nC, nq=len(sp), p_shadow=d['p_shadow'])
    for part in ('shadow', 'store_final'):
        S = d[part]; chk = S['chk'].numpy(); exk = S['exk'].numpy(); ok = exk + 1200 < nC
        s9 = S['s9'].numpy()[ok]; ms = S['ms'].numpy()[ok]; y = lab(chk[ok]); dd = dist(chk[ok])
        r = dict(n=int(ok.sum()), n_ev=int(y.sum()))
        for name, sc in (('s9', s9), ('m60', ms[:, 0]), ('m300', ms[:, 1]), ('m20', ms[:, 2]), ('s9+m20', s9 + ms[:, 2])):
            r['auc_' + name] = auroc(sc, y); r['top20_' + name] = top_hit(sc, y)[1]
        r['base'] = float(y.mean()) if len(y) else np.nan
        if part == 'store_final':
            cnt = S['cnt'].numpy()[ok].astype(float)
            r['auc_s9_cnt'] = auroc(s9, y, cnt); r['auc_m20_cnt'] = auroc(ms[:, 2], y, cnt)
        # where do high-m20 non-evidence tokens sit (seconds to nearest evidence span)
        if part == 'shadow' and len(y):
            hi = ms[:, 2] >= np.quantile(ms[:, 2], 0.8)
            r['dist_hi_nonev_median'] = float(np.median(dd[hi & ~y])) if (hi & ~y).any() else np.nan
            r['dist_lo_nonev_median'] = float(np.median(dd[~hi & ~y])) if (~hi & ~y).any() else np.nan
        out[part] = r
        if part == 'shadow': sh_m20, sh_y = ms[:, 2], y
        else: st_m20, st_s9, st_y = ms[:, 2], s9, y
    # union: shadows weighted 1/p, store entries weight 1; 'rescue' = share of evidence shadows whose m20 >= the 10th pct of store m20
    if len(st_m20) and sh_y.any():
        out['rescue_ev'] = float((sh_m20[sh_y] >= np.quantile(st_m20, 0.10)).mean())
        out['rescue_nonev'] = float((sh_m20[~sh_y] >= np.quantile(st_m20, 0.10)).mean())
        sc = np.concatenate([sh_m20, st_m20]); yy = np.concatenate([sh_y, st_y]); ww = np.concatenate([np.full(len(sh_y), 1 / d['p_shadow']), np.ones(len(st_y))])
        out['union_auc_m20'] = auroc(sc, yy, ww)
        s9u = np.concatenate([d['shadow']['s9'].numpy()[d['shadow']['exk'].numpy() + 1200 < nC], st_s9])
        out['union_auc_s9'] = auroc(s9u, yy, ww)
    rows.append(out)
json.dump(rows, open(f'{OUT}/per_video.json', 'w'), indent=1, default=float)
rng = np.random.default_rng(0)
def boot(vals, B=10000):
    vals = np.array([x for x in vals if np.isfinite(x)]); n = len(vals)
    if n == 0: return (np.nan, np.nan, np.nan, 0)
    m = rng.integers(0, n, (B, n)); bs = vals[m].mean(1)
    return (float(vals.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), n)
P = []
use = [r for r in rows if r['shadow']['n_ev'] >= 5 and r['shadow']['n'] - r['shadow']['n_ev'] >= 5]
P.append(f'evidence span threshold {THR:.0f} s; videos {len(rows)}; with >=5 evidence shadow tokens (main analysis) {len(use)}')
P.append('shadow tokens used (20-min window complete): total %d, evidence %d, base rate median %.3f' % (sum(r['shadow']['n'] for r in rows), sum(r['shadow']['n_ev'] for r in rows), np.median([r['shadow']['base'] for r in use])))
P.append('\n== MAIN (shadow = evicted tokens): per-video AUROC, mean [95% CI over videos] ==')
for k in ('s9', 'm60', 'm300', 'm20', 's9+m20'):
    P.append('  AUROC %-7s %.3f [%.3f, %.3f]' % ((k,) + boot([r['shadow']['auc_' + k] for r in use])[:3]))
for k in ('m60', 'm300', 'm20'):
    m, lo, hi, n = boot([r['shadow']['auc_' + k] - r['shadow']['auc_s9'] for r in use])
    P.append('  Delta AUROC %s - s9 = %+.3f [%+.3f, %+.3f] (n=%d)' % (k, m, lo, hi, n))
m, lo, hi, n = boot([r['shadow']['auc_m20'] - r['shadow']['auc_s9'] for r in use])
verdict = 'PASS (card 2 -> step 2)' if (m >= 0.03 and lo > 0) else 'CLOSE (card 2 closed before GPU)'
P.append(f'  PRE-REGISTERED VERDICT: {verdict}   [rule: Delta >= +0.03 and CI lower > 0]')
P.append('  videos with Delta > 0: %d / %d' % (sum((r['shadow']['auc_m20'] - r['shadow']['auc_s9']) > 0 for r in use), len(use)))
P.append('\n== secondary: top-20% evidence hit rate (shadow), mean over videos; random = base rate ==')
for k in ('s9', 'm60', 'm300', 'm20'):
    P.append('  %-5s %.3f [%.3f, %.3f]' % ((k,) + boot([r['shadow']['top20_' + k] for r in use])[:3]))
P.append('  base  %.3f' % np.mean([r['shadow']['base'] for r in use]))
P.append('\n== secondary: surviving store entries (store_final) ==')
use2 = [r for r in rows if r['store_final']['n_ev'] >= 5 and r['store_final']['n'] - r['store_final']['n_ev'] >= 5]
for k in ('s9', 'm20'):
    P.append('  AUROC %-4s %.3f [%.3f, %.3f] (n=%d)' % ((k,) + boot([r['store_final']['auc_' + k] for r in use2])))
P.append('  Delta m20 - s9 = %+.3f [%+.3f, %+.3f] (n=%d)' % boot([r['store_final']['auc_m20'] - r['store_final']['auc_s9'] for r in use2]))
P.append('  count-weighted: s9 %.3f, m20 %.3f' % (np.nanmean([r['store_final']['auc_s9_cnt'] for r in use2]), np.nanmean([r['store_final']['auc_m20_cnt'] for r in use2])))
P.append('\n== secondary: union (shadow weighted 1/p + store) ==')
u = [r for r in use if 'union_auc_m20' in r]
P.append('  AUROC s9 %.3f, m20 %.3f; Delta %+.3f [%+.3f, %+.3f]' % ((np.mean([r['union_auc_s9'] for r in u]), np.mean([r['union_auc_m20'] for r in u])) + boot([r['union_auc_m20'] - r['union_auc_s9'] for r in u])[:3]))
P.append('  evidence shadows with m20 >= 10th pct of store m20: %.3f ; non-evidence shadows: %.3f' % (np.mean([r['rescue_ev'] for r in u]), np.mean([r['rescue_nonev'] for r in u])))
P.append('\n== secondary: high-m20 non-evidence shadows, median seconds to nearest evidence span (video median of medians) ==')
P.append('  top-20%% m20: %.0f s ; rest: %.0f s' % (np.nanmedian([r['shadow']['dist_hi_nonev_median'] for r in use]), np.nanmedian([r['shadow']['dist_lo_nonev_median'] for r in use])))
open(f'{OUT}/analysis_r26.txt', 'w').write('\n'.join(P) + '\n'); print('\n'.join(P))
