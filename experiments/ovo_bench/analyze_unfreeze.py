"""ovo-06 analysis. Usage: python analyze_unfreeze.py results/lvb_unfreeze [--qfile data/lvb_full_stream.jsonl]
Accuracy: paired differences of age / decay against the same-run frozen stream (store A), bootstrap over videos (2,000 draws, seed 0),
on questions answered by every variant; per LVBench question type. Log files (<dir>/log/*.pt): shadow-token Spearman between the 9-s score
and post-window accumulation (per video, then median), fingerprint hit mass vs store mass. Writes <dir>_summary.json."""
import sys, os, glob, json, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('d'); ap.add_argument('--qfile', default='data/lvb_full_stream.jsonl'); ap.add_argument('--nolog', action='store_true')
args = ap.parse_args(); D = args.d.rstrip('/')
VARS = ['frozen', 'age', 'decay']
qs = {}; vrows = []
for f in sorted(glob.glob(f'{D}/p*.jsonl')):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r['kind'] == 'q': qs.setdefault(r['id'], {})[r['reading']] = r
        elif r['kind'] == 'video': vrows.append(r)
vrows = list({(r['video'], r['variant']): r for r in vrows}.values())   # keep the last row per (video, variant)
NQ = sum(1 for _ in open(args.qfile))
ids_all = sorted(i for i, d in qs.items() if all(v in d for v in VARS))
ids = [i for i in ids_all if len({qs[i][v]['gpu'] for v in VARS}) == 1]           # headline: all three variants on the same GPU type
ids_job = set(i for i in ids if len({qs[i][v]['job'] for v in VARS}) == 1)        # sensitivity: also the same job
out = dict(n_questions_file=NQ, n_complete=len(ids_all), n_same_gpu=len(ids), n_same_job=len(ids_job), n_any=len(qs))
print(f'questions with all 3 variants: {len(ids_all)} / {NQ}; same GPU type: {len(ids)}; same job: {len(ids_job)} (any variant: {len(qs)})')
print('GPU types (frozen rows):', dict(__import__('collections').Counter(qs[i]['frozen']['gpu'] for i in ids)))
rng_mis = [v for v in {r['video'] for r in vrows} if len({r.get('rng_end') for r in vrows if r['video'] == v}) > 1]
out['videos_rng_mismatch'] = rng_mis; print('videos whose end-of-stream RNG state differs across variants:', len(rng_mis), rng_mis[:5])
gpu = {}
for r in vrows: gpu.setdefault(r['video'], {}).setdefault(r['variant'], set()).add(r.get('gpu'))
mixed = sorted(v for v, d in gpu.items() if len(set().union(*d.values())) > 1)
out['videos_mixed_gpu'] = mixed; print('videos whose variants ran on more than one GPU type:', len(mixed), mixed[:10])
vid = np.array([qs[i]['frozen']['video'] for i in ids]); task = np.array([qs[i]['frozen']['task'] for i in ids])
C = {v: np.array([qs[i][v]['correct'] for i in ids], float) for v in VARS}
uv = sorted(set(vid)); vix = {v: j for j, v in enumerate(uv)}; vi = np.array([vix[v] for v in vid])
def boot(a, b, mask=None, n=2000, seed=0):
    m = np.ones(len(a), bool) if mask is None else mask
    d = (a - b)[m]; g = vi[m]; vs = np.unique(g); S = np.zeros(len(uv)); N = np.zeros(len(uv))
    np.add.at(S, g, d); np.add.at(N, g, 1)
    rng = np.random.RandomState(seed); est = []
    for _ in range(n):
        s = rng.choice(vs, len(vs), replace=True); est.append(S[s].sum() / max(1, N[s].sum()))
    lo, hi = np.percentile(est, [2.5, 97.5])
    return dict(diff=100 * float(d.mean()), lo=100 * float(lo), hi=100 * float(hi), n=int(m.sum()), only_a=int(((a > b) & m).sum()), only_b=int(((b > a) & m).sum()))
def fmt(x): return f"{x['diff']:+.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}] (n={x['n']}, only first {x['only_a']} / only second {x['only_b']})"
out['acc'] = {v: 100 * float(C[v].mean()) for v in VARS}
print('accuracy (%):', {v: round(out['acc'][v], 1) for v in VARS})
out['paired'] = {}
for v in ['age', 'decay']:
    out['paired'][f'{v}-frozen'] = boot(C[v], C['frozen']); print(f'{v} - frozen:', fmt(out['paired'][f'{v}-frozen']))
out['paired']['decay-age'] = boot(C['decay'], C['age']); print('decay - age:', fmt(out['paired']['decay-age']))
jm = np.array([i in ids_job for i in ids])
for v in ['age', 'decay']:
    out['paired'][f'{v}-frozen_samejob'] = boot(C[v], C['frozen'], jm); print(f'{v} - frozen (same job only):', fmt(out['paired'][f'{v}-frozen_samejob']))
out['by_type'] = {}
for t in sorted(set(task)):
    m = task == t; e = {v: 100 * float(C[v][m].mean()) for v in VARS}
    for v in ['age', 'decay']: e[f'{v}-frozen'] = boot(C[v], C['frozen'], m)
    out['by_type'][t] = e
    flag = [v for v in ['age', 'decay'] if t == 'key information retrieval' and e[f'{v}-frozen']['diff'] < -3]
    print(f'{t} (n={int(m.sum())}): frozen {e["frozen"]:.1f} age {e["age"]:.1f} decay {e["decay"]:.1f} | age-frozen {fmt(e["age-frozen"])} | decay-frozen {fmt(e["decay-frozen"])}' + (f'  FLAG drop>3: {flag}' if flag else ''))
# store composition at video end
for v in VARS:
    R = [r for r in vrows if r['variant'] == v and r.get('store_age_q')]
    if R:
        out.setdefault('store_end', {})[v] = dict(age_median_s=float(np.median([r['store_age_q'][2] for r in R])), frac_last600=float(np.mean([r['store_frac_last600'] for r in R])),
                                                  frac_first_half=float(np.mean([r['store_frac_first_half'] for r in R])), sec_per_chunk=float(np.mean([r['sec_per_chunk'] for r in R])))
print('store at video end (mean over videos):', json.dumps(out.get('store_end'), indent=None))
def rank(x):
    o = np.argsort(x, kind='mergesort'); r = np.empty(len(x)); r[o] = np.arange(len(x)); xs = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]: j += 1
        if j > i: r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r
def spear(a, b):
    if len(a) < 20: return float('nan')
    ra, rb = rank(a), rank(b); return float(np.corrcoef(ra, rb)[0, 1])
if not args.nolog:
    import torch
    LG = sorted(glob.glob(f'{D}/log/*.pt')); print('log files:', len(LG))
    sv = []; fv = []
    for f in LG:
        z = torch.load(f, weights_only=False); s = {k: v.numpy() for k, v in z['shadow'].items()}; e = dict(video=z['video'], nC=z['nC'], n_shadow=len(s['s9']))
        for j, T in enumerate(z['ms_t']):
            ok = np.isfinite(s['ms'][:, j]); e[f'n_{T}'] = int(ok.sum())
            e[f'rho_{T}'] = spear(s['s9'][ok], s['ms'][ok, j]); e[f'rho_tot_{T}'] = spear(s['s9'][ok], s['s9'][ok] + s['ms'][ok, j])
            e[f'post_over_s9_{T}'] = float(np.median(s['ms'][ok, j] / np.maximum(s['s9'][ok], 1e-9))) if ok.any() else float('nan')
            if ok.sum() >= 20:   # top-decile agreement: of the top 10% by post-window value, share also in the top 10% by 9-s score
                q1 = np.quantile(s['ms'][ok, j], 0.9); q2 = np.quantile(s['s9'][ok], 0.9); top = s['ms'][ok, j] >= q1
                e[f'top10_overlap_{T}'] = float((s['s9'][ok][top] >= q2).mean())
        sf = {k: v.numpy() for k, v in z['store_final'].items()}; ok = np.isfinite(sf['ms'][:, 2])
        e['store_n_1200'] = int(ok.sum()); e['store_rho_1200'] = spear(sf['s9'][ok], sf['ms'][ok, 2])
        sv.append(e)
        per = z['per']; pr = [p for p in per if p['n_fp'] > 0 and p['store_fp'] > 0]
        if not pr: print('no fingerprints for', z['video']); continue
        ratio = np.array([p['fp_hit'] / p['store_fp'] for p in pr]); per_entry = np.array([(p['fp_hit'] / p['n_fp']) / (p['store_fp'] / max(1, p['n_store'])) for p in pr])
        age = np.sum([p['fp_age'] for p in pr], 0); dwl = np.sum([p['fp_dwell'] for p in pr], 0); ndw = np.sum([p['n_fp_dwell'] for p in pr], 0)
        shr = np.array([p['shadow'] / p['store_sh'] for p in per if p['n_shadow'] > 0 and p['store_sh'] > 0])
        fv.append(dict(video=z['video'], ratio_median=float(np.median(ratio)), ratio_pooled=float(sum(p['fp_hit'] for p in pr) / sum(p['store_fp'] for p in pr)),
                       per_entry_median=float(np.median(per_entry)), age_share=(age / age.sum()).tolist(), dwell_share=(dwl / dwl.sum()).tolist(),
                       dwell_count_share=(ndw / ndw.sum()).tolist(), shadow_over_store_median=float(np.median(shr)) if len(shr) else float('nan'),
                       n_fp_mean=float(np.mean([p['n_fp'] for p in pr])),
                       fresh_hit_share=float(sum(p['fp_fresh'] for p in pr) / max(1e-12, sum(p['fp_hit'] for p in pr))),
                       fresh_count_share=float(sum(p['n_fp_fresh'] for p in pr) / sum(p['n_fp'] for p in pr))))
    out['shadow_per_video'] = sv; out['fp_per_video'] = fv
    if sv:
        for T in (60, 300, 1200):
            r_ = np.array([e[f'rho_{T}'] for e in sv]); rt = np.array([e[f'rho_tot_{T}'] for e in sv])
            out[f'shadow_rho_{T}_median'] = float(np.nanmedian(r_)); out[f'shadow_rho_tot_{T}_median'] = float(np.nanmedian(rt))
            print(f'shadow Spearman(9-s score, post-window {T} s): median {np.nanmedian(r_):.3f} (IQR {np.nanpercentile(r_, 25):.3f}-{np.nanpercentile(r_, 75):.3f}, videos {np.isfinite(r_).sum()}); '
                  f'with 9 s included {np.nanmedian(rt):.3f}; median post/9s {np.nanmedian([e[f"post_over_s9_{T}"] for e in sv]):.2f}; '
                  f'top-10% overlap {np.nanmedian([e.get(f"top10_overlap_{T}", np.nan) for e in sv]):.2f}; tokens with value {sum(e[f"n_{T}"] for e in sv)}')
        r_ = np.array([e['store_rho_1200'] for e in sv]); out['store_rho_1200_median'] = float(np.nanmedian(r_))
        print(f'stored tokens at video end, Spearman(9-s, post 1200 s): median {np.nanmedian(r_):.3f} (tokens {sum(e["store_n_1200"] for e in sv)})')
        print('shadows per video: median', np.median([e['n_shadow'] for e in sv]))
    if fv:
        rm = np.array([e['ratio_median'] for e in fv]); out['fp_ratio_median_of_video_medians'] = float(np.median(rm))
        out['fp_ratio_pooled_median'] = float(np.median([e['ratio_pooled'] for e in fv])); out['fp_per_entry_median'] = float(np.median([e['per_entry_median'] for e in fv]))
        age = np.mean([e['age_share'] for e in fv], 0); dw = np.mean([e['dwell_share'] for e in fv], 0); dc = np.mean([e['dwell_count_share'] for e in fv], 0)
        out['fp_age_share_mean'] = age.tolist(); out['fp_dwell_share_mean'] = dw.tolist(); out['fp_dwell_count_share_mean'] = dc.tolist()
        print(f'fingerprint hit / store mass: median over videos of per-chunk medians {np.median(rm):.4f} (IQR {np.percentile(rm, 25):.4f}-{np.percentile(rm, 75):.4f}); '
              f'pooled {out["fp_ratio_pooled_median"]:.4f}; per entry {out["fp_per_entry_median"]:.3f}; mean table size {np.mean([e["n_fp_mean"] for e in fv]):.0f}')
        print('hit share by time since eviction [0-10, 10-60, 60-300, 300-1200, >1200 s]:', np.round(age, 3).tolist())
        print('hit share by store dwell [<10, 10-60, 60-300, >300 s]:', np.round(dw, 3).tolist(), '| share of table entries:', np.round(dc, 3).tolist())
        out['fp_fresh_hit_share_mean'] = float(np.mean([e['fresh_hit_share'] for e in fv])); out['fp_fresh_count_share_mean'] = float(np.mean([e['fresh_count_share'] for e in fv]))
        print(f'evicted in the step the group was formed (recent) vs after surviving in the store (long-term): hit share {out["fp_fresh_hit_share_mean"]:.3f} / '
              f'{1 - out["fp_fresh_hit_share_mean"]:.3f}; table share {out["fp_fresh_count_share_mean"]:.3f} / {1 - out["fp_fresh_count_share_mean"]:.3f}')
        print('shadow mass / store mass (median of video medians):', round(float(np.nanmedian([e['shadow_over_store_median'] for e in fv])), 4))
# pre-registered decision rules (primary rho = post-window accumulation only, 20 min; paired differences on same-GPU questions)
pa, pd = out['paired']['age-frozen']['diff'], out['paired']['decay-frozen']['diff']
if 'shadow_rho_1200_median' in out:
    out['card1_closed'] = bool(pa <= 0 and pd <= 0 and out['shadow_rho_1200_median'] >= 0.85)
    print(f"CARD 1: age-frozen {pa:+.2f}, decay-frozen {pd:+.2f}, shadow rho(9 s, 20 min) median {out['shadow_rho_1200_median']:.3f} -> {'CLOSED' if out['card1_closed'] else 'passes step 0'}")
if 'fp_ratio_median_of_video_medians' in out:
    out['card2_closed'] = bool(out['fp_ratio_median_of_video_medians'] < 0.02)
    print(f"CARD 2: fingerprint hit / store mass median {out['fp_ratio_median_of_video_medians']:.4f} -> {'CLOSED' if out['card2_closed'] else 'not closed'}")
kir = out['by_type'].get('key information retrieval', {})
for v in ['age', 'decay']:
    if kir and kir[f'{v}-frozen']['diff'] < -3: print(f'FLAG: key information retrieval drops by more than 3 points under {v}')
json.dump(out, open(f'{D}_summary.json', 'w'), indent=1, default=float); print('wrote', f'{D}_summary.json')
