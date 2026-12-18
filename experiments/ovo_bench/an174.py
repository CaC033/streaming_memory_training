"""ovo-174 analysis (CPU). Usage: python an174.py <results dir, e.g. results/r174/lvb20>
Accuracy per read (original order, mean of the 4 cyclic orders, order-averaged scores, first-option share), paired differences with a
video-level bootstrap (10,000 draws) and flips at the original order; then the offline evidence diagnostic (uses LVBench evidence spans
<= 120 s, as ovo-170): does the subtracted attention sit on the evidence seconds more than the raw attention?
Rules (written 2026-12-18 before any run; the pilot only decides whether the full set is run):
  R1 subtraction sharpens: in the judge layer with the higher `sub` median, the enrichment of `sub` (share of the attention on the
     evidence seconds / share of the STORED ENTRIES in those seconds) has a median >= 1.5 AND log2(sub / raw), mean over videos, has a
     95% CI above 0. (Review 174: the smoothed-timeline row is divided by the share of seconds, so a memory that keeps more entries
     in evidence seconds raises it without any attention effect; it is printed but does not decide.)
  R2 propose the full set to the user: R1 AND sub - plain >= +1.0 point (mean of 4 orders, point estimate) AND sub - other > 0
     (sub - other = 0 would mean the bias is not question-specific)."""
import sys, os, json, glob, math
import numpy as np
D = sys.argv[1]; EVMAX = 120.0; NB = 10000; rng = np.random.default_rng(0)
rows = []; vrows = {}
for f in sorted(glob.glob(f'{D}/*.jsonl')):
    for l in open(f):
        r = json.loads(l)
        if r['kind'] == 'q': rows.append(r)
        elif r['kind'] == 'video': vrows[r['video']] = r
vids = sorted({r['video'] for r in rows}); ARMS = [a for a in ['plain', 'raw', 'sub', 'sub_ts', 'other'] if all(f'{a}@o0' in r['lg'] for r in rows)]
P = print
P(f'# ovo-174 analysis of {D}: {len(vids)} videos, {len(rows)} questions; reads {ARMS}')
P('checks:', {v: vrows[v]['smoke'].get('pass') for v in vids if vrows[v].get('smoke')}, '| judge layers', sorted({tuple(vrows[v]['judge_layers']) for v in vids}),
  '| cr_scale min', min(vrows[v]['cr_scale'] for v in vids), '| stored per layer (first video)', vrows[vids[0]]['old_per_layer'])
def ok(r, a, k): return int(int(np.argmax(r['lg'][f'{a}@o{k}'])) == (r['gt'] - k) % 4)
def oavg(r, a):
    tot = np.zeros(4)
    for k in range(4):
        lg = r['lg'][f'{a}@o{k}']
        for o in range(4): tot[o] += lg[(o - k) % 4]
    return int(int(np.argmax(tot)) == r['gt'])
M = {a: dict(o0=np.array([ok(r, a, 0) for r in rows], float), m4=np.array([np.mean([ok(r, a, k) for k in range(4)]) for r in rows]),
             oa=np.array([oavg(r, a) for r in rows], float), pa=np.array([int(np.argmax(r['lg'][f'{a}@o0'])) == 0 for r in rows], float)) for a in ARMS}
vid = np.array([vids.index(r['video']) for r in rows]); byv = [np.nonzero(vid == j)[0] for j in range(len(vids))]
def boot(x, sel=None):
    """mean of x over questions (optionally a subset), 95% CI resampling videos."""
    idx = [b if sel is None else b[sel[b]] for b in byv]; idx = [b for b in idx if len(b)]
    s = np.array([x[b].sum() for b in idx]); n = np.array([len(b) for b in idx], float)
    dr = rng.integers(0, len(idx), size=(NB, len(idx))); est = s[dr].sum(1) / n[dr].sum(1)
    return 100 * s.sum() / n.sum(), 100 * np.percentile(est, 2.5), 100 * np.percentile(est, 97.5), int(n.sum())
P('\n| read | original order | mean of 4 orders | order-averaged scores | first option % (orig) |\n|---|---|---|---|---|')
for a in ARMS: P(f"| {a} | {100 * M[a]['o0'].mean():.1f} | {100 * M[a]['m4'].mean():.1f} | {100 * M[a]['oa'].mean():.1f} | {100 * M[a]['pa'].mean():.1f} |")
P(f"(first option is correct for {100 * np.mean([r['gt'] == 0 for r in rows]):.1f}% of the questions)")
PAIRS = [(a, b) for a, b in [('raw', 'plain'), ('sub', 'plain'), ('sub', 'raw'), ('sub', 'other'), ('other', 'plain'), ('sub_ts', 'sub'), ('sub_ts', 'plain')] if a in ARMS and b in ARMS]
P('\n| difference | original order [95% CI] | flips + / - | mean of 4 orders [95% CI] | order-averaged [95% CI] |\n|---|---|---|---|---|')
DIF = {}
for a, b in PAIRS:
    d0 = boot(M[a]['o0'] - M[b]['o0']); d4 = boot(M[a]['m4'] - M[b]['m4']); da = boot(M[a]['oa'] - M[b]['oa']); DIF[(a, b)] = (d0, d4, da)
    up = int(((M[a]['o0'] == 1) & (M[b]['o0'] == 0)).sum()); dn = int(((M[a]['o0'] == 0) & (M[b]['o0'] == 1)).sum())
    P(f'| {a} - {b} | {d0[0]:+.1f} [{d0[1]:+.1f}, {d0[2]:+.1f}] | {up} / {dn} | {d4[0]:+.1f} [{d4[1]:+.1f}, {d4[2]:+.1f}] | {da[0]:+.1f} [{da[1]:+.1f}, {da[2]:+.1f}] |')
nts = np.array([r['meta'].get('n_ts', 0) > 0 for r in rows])
if 'sub_ts' in ARMS:
    P(f'\nquestions with a time written in the stem: {int(nts.sum())} / {len(rows)}')
    P('| group | n | plain | sub | sub_ts | sub_ts - sub (mean of 4 orders) [95% CI] | sub - plain (mean of 4 orders) [95% CI] |\n|---|---|---|---|---|---|---|')
    for nm, sel in (('time in the stem', nts), ('no time in the stem', ~nts)):
        if sel.sum() == 0: continue
        d = boot(M['sub_ts']['m4'] - M['sub']['m4'], sel); e = boot(M['sub']['m4'] - M['plain']['m4'], sel)
        P(f"| {nm} | {int(sel.sum())} | {100 * M['plain']['m4'][sel].mean():.1f} | {100 * M['sub']['m4'][sel].mean():.1f} | {100 * M['sub_ts']['m4'][sel].mean():.1f} | {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] | {e[0]:+.1f} [{e[1]:+.1f}, {e[2]:+.1f}] |")
byid = {r['id']: r for r in rows}
def gap(r):
    o = byid.get(r['meta'].get('other_id'))
    if o is None or r.get('ev_a') is None or o.get('ev_a') is None: return np.nan
    a1, b1 = sorted([float(r['ev_a']), float(r['ev_b'])]); a2, b2 = sorted([float(o['ev_a']), float(o['ev_b'])]); return max(0.0, max(a1, a2) - min(b1, b2))
if 'other' in ARMS:
    gp = np.array([gap(r) for r in rows]); far = gp > 60.0
    if far.sum():
        d = boot(M['sub']['m4'] - M['other']['m4'], far); d0 = boot(M['sub']['o0'] - M['other']['o0'], far)
        P(f'\nsub - other where the control question\'s evidence is more than 60 s away ({int(far.sum())} of {len(rows)} questions): original order {d0[0]:+.1f} [{d0[1]:+.1f}, {d0[2]:+.1f}], mean of 4 orders {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]')
# ---- evidence diagnostic (offline: uses annotations)
E = {}; skipped = dict(no_span=0, long_span=0, outside=0, no_stored=0)
for r in rows:
    if r.get('ev_a') is None or r.get('ev_b') is None: skipped['no_span'] += 1; continue
    a, b = sorted([float(r['ev_a']), float(r['ev_b'])])
    if b - a > EVMAX: skipped['long_span'] += 1; continue
    nC = r['nC']; lo = int(math.floor(a)); hi = min(max(int(math.ceil(b)), lo + 1), nC)
    if lo >= nC: skipped['outside'] += 1; continue
    Z = np.load(f"{D}/{r['video']}.tl.npz"); ev = np.arange(lo, hi); d = dict(video=r['video'], nev=len(ev), nC=nC); JL = vrows[r['video']]['judge_layers']
    for x in ('raw', 'sub'):
        tl = Z[f"q{r['id']}_{x}"].astype(np.float64); d[f'tl_{x}'] = (tl[ev].sum() / max(tl.sum(), 1e-30)) / (len(ev) / nC)
        k = int(math.ceil(0.05 * nC)); top = np.argsort(-tl)[:k]; d[f'hit_{x}'] = float(np.any((top >= lo) & (top < hi)))
        for li in JL:
            c = Z[f"q{r['id']}_L{li}_c{x}"].astype(np.float64); n = Z[f'cnt_L{li}'].astype(np.float64)
            d[f'L{li}_{x}'] = (c[ev].sum() / max(c.sum(), 1e-30)) / (n[ev].sum() / n.sum()) if n[ev].sum() > 0 else np.nan
    d['chance_hit'] = 1.0 - (1.0 - math.ceil(0.05 * nC) / nC) ** len(ev)
    if all(np.isnan(d[f'L{li}_raw']) for li in JL): skipped['no_stored'] += 1
    E[r['id']] = d
ns_ = skipped.pop('no_stored')
P(f'\n## Evidence diagnostic (offline). Questions with a span <= {EVMAX:.0f} s: {len(E)}; left out: {skipped}; of the {len(E)}, {ns_} have no stored entry in their evidence seconds in any judge layer (in the timeline row only)')
P('enrichment = share of the attention on the evidence seconds / share of those seconds (per layer: share of the stored entries, decides R1; timeline: share of all seconds, printed only).')
P('| measure | raw median | sub median | raw share > 1 | sub share > 1 | log2(sub / raw), mean over videos [95% CI] | n |\n|---|---|---|---|---|---|---|')
ev_vid = sorted({d['video'] for d in E.values()}); res = {}
def lr_boot(key):
    per = []
    for v in ev_vid:
        x = [math.log2((d[f'{key}_sub'] + 0.01) / (d[f'{key}_raw'] + 0.01)) for d in E.values() if d['video'] == v and not np.isnan(d[f'{key}_raw'])]
        if x: per.append(np.mean(x))
    per = np.array(per); dr = rng.integers(0, len(per), size=(NB, len(per))); est = per[dr].mean(1)
    return per.mean(), np.percentile(est, 2.5), np.percentile(est, 97.5)
keys = ['tl'] + [f'L{li}' for li in sorted({li for v in vids for li in vrows[v]['judge_layers']})]
for key in keys:
    xr = np.array([d[f'{key}_raw'] for d in E.values() if not np.isnan(d.get(f'{key}_raw', np.nan))]); xs = np.array([d[f'{key}_sub'] for d in E.values() if not np.isnan(d.get(f'{key}_sub', np.nan))])
    m, lo_, hi_ = lr_boot(key); res[key] = (float(np.median(xs)) if len(xs) else float('nan'), lo_)
    P(f"| {'smoothed timeline' if key == 'tl' else 'layer ' + key[1:] + ' (stored entries)'} | {np.median(xr):.2f} | {np.median(xs):.2f} | {np.mean(xr > 1):.3f} | {np.mean(xs > 1):.3f} | {m:+.3f} [{lo_:+.3f}, {hi_:+.3f}] | {len(xs)} |")
hr = np.mean([d['hit_raw'] for d in E.values()]); hs = np.mean([d['hit_sub'] for d in E.values()]); ch = np.mean([d['chance_hit'] for d in E.values()])
P(f'evidence inside the top 5% of seconds of the smoothed timeline: raw {hr:.3f}, sub {hs:.3f} (rough chance {ch:.3f})')
lam = {}; gg = {a: [] for a in ('raw', 'sub', 'other', 'sub_ts')}; bb = {a: [] for a in gg}
for r in rows:
    for li, x in r['meta'].get('sub', {}).get('lam', {}).items(): lam.setdefault(li, []).extend(x)
    for a in gg:
        if f'{a}_bias' in r['meta'] and r['meta'][f'{a}_bias'].get('trig'): gg[a].append(r['meta'][f'{a}_bias']['g']); bb[a].append((r['meta'][f'{a}_bias']['bmin'], r['meta'][f'{a}_bias']['bmax']))
P('projection coefficient (mean over questions and KV heads) per judge layer:', {li: round(float(np.mean(x)), 2) for li, x in lam.items()}, '| mean gate g per read:', {a: round(float(np.mean(x)), 3) for a, x in gg.items() if x},
  '| mean lowest / highest bias per read (logits):', {a: [round(float(np.mean([y[0] for y in x])), 2), round(float(np.mean([y[1] for y in x])), 2)] for a, x in bb.items() if x})
# premise (review 174): is the template part the same for different questions of a video? mean pairwise correlation over seconds
def pc(kind, li):
    out = []
    for v in vids:
        Z = np.load(f'{D}/{v}.tl.npz'); n = Z[f'cnt_L{li}'].astype(np.float64); keep = n > 0; ids_ = [r['id'] for r in rows if r['video'] == v]
        X = np.stack([Z[f'q{i}_L{li}_c{kind}'].astype(np.float64)[keep] / n[keep] for i in ids_ if f'q{i}_L{li}_c{kind}' in Z.files]) if any(f'q{i}_L{li}_c{kind}' in Z.files for i in ids_) else np.zeros((0, 0))
        if X.shape[0] >= 2 and X.shape[1] >= 3:
            C = np.corrcoef(X); out.append(float(np.nanmean(C[np.triu_indices(X.shape[0], 1)])))
    return float(np.mean(out)) if out else float('nan')
P('mean correlation between two questions of the same video, of the attention per stored entry per second (1 = identical for every question):')
P('| judge layer | template part | raw | after subtraction |\n|---|---|---|---|')
for key in keys[1:]: P(f'| {key[1:]} | {pc("tmpl", key[1:]):.3f} | {pc("raw", key[1:]):.3f} | {pc("sub", key[1:]):.3f} |')
lk = [k_ for k_ in keys[1:] if not np.isnan(res[k_][0])]; best = max(lk, key=lambda k_: res[k_][0]) if lk else None
R1 = bool(best is not None and res[best][0] >= 1.5 and res[best][1] > 0)
R2 = bool(R1 and ('sub', 'plain') in DIF and DIF[('sub', 'plain')][1][0] >= 1.0 and ('sub', 'other') in DIF and DIF[('sub', 'other')][1][0] > 0)
P(f"\nRules: R1 subtraction sharpens (layer {best[1:] if best else '-'}: sub median >= 1.5 and log2 ratio CI above 0): {R1}; R2 propose the full set (R1, sub - plain >= +1.0, sub - other > 0): {R2}")
tot = sum(vrows[v]['total'] for v in vids); P(f'GPU time (sum of per-video totals): {tot / 3600:.2f} h; GPUs: {sorted({vrows[v]["gpu"] for v in vids})}; jobs: {sorted({vrows[v]["job"] for v in vids})}')
