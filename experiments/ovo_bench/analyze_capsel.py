"""ovo-09 analysis. Usage: python analyze_capsel.py <outdir> [summary.json]
Reads <outdir>/v/<video>.jsonl (written atomically by ovo_stream11.py, last row kind='vdone').
Pre-registered (card 4, any one closes that caption type; both closed -> card 4 closed):
  (1) overlap: per video, median over caption units of |top10% by later-use AND top10% by caption attribution| / k; median over videos > 0.80
  (2) evidence retention: event understanding + summarization questions, kept visual tokens in the annotated evidence span at answer time
      (real tokens, recent + pending + store), ratio of sums mixed / original store A - 1 < 0.10
CI: bootstrap over videos (2,000 draws, seed 0)."""
import sys, os, glob, json, collections
import numpy as np
D = sys.argv[1]; OUTJ = sys.argv[2] if len(sys.argv) > 2 else None
MS = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results'
rows = collections.defaultdict(list); vids = []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    rs = [json.loads(l) for l in open(f)]
    assert rs[-1]['kind'] == 'vdone', f
    vids.append(rs[-1]['video'])
    for r in rs: rows[r['kind']].append(r)
VARS = rows['vdone'][0]['variants']; XS = [x for x in VARS if x in ('Xold', 'Xhr')]
print('videos', len(vids), 'variants', VARS)
out = dict(videos=vids, variants=VARS)
# integrity: same RNG end state and GPU per video across variants
vrow = {(r['video'], r['variant']): r for r in rows['video']}
bad = [v for v in vids if len({vrow[(v, x)]['rng_end'] for x in VARS}) != 1 or len({vrow[(v, x)]['gpu'] for x in VARS}) != 1]
print('videos with differing rng_end or gpu across variants:', bad); out['integrity_bad'] = bad
out['gpus'] = dict(collections.Counter(vrow[(v, VARS[0])]['gpu'] for v in vids))
rng = np.random.default_rng(0); NB = 2000
vix = {v: i for i, v in enumerate(vids)}
def boot_ratio(num, den, vid):
    """ratio of sums num/den - 1, bootstrap over videos."""
    vid = np.array([vix[v] for v in vid]); nv = len(vids)
    sn = np.bincount(vid, weights=num, minlength=nv); sd = np.bincount(vid, weights=den, minlength=nv)
    est = sn.sum() / max(sd.sum(), 1e-9) - 1; r = np.random.default_rng(0); bs = []
    for _ in range(NB):
        ix = r.integers(0, nv, nv); bs.append(sn[ix].sum() / max(sd[ix].sum(), 1e-9) - 1)
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
def boot_diff(a, b, vid):
    vid = np.array([vix[v] for v in vid]); nv = len(vids); d = np.asarray(a, float) - np.asarray(b, float)
    s = np.bincount(vid, weights=d, minlength=nv); n = np.bincount(vid, minlength=nv).astype(float)
    est = s.sum() / n.sum(); r = np.random.default_rng(0); bs = []
    for _ in range(NB):
        ix = r.integers(0, nv, nv); bs.append(s[ix].sum() / max(n[ix].sum(), 1))
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
# ---- (1) overlap
ov = {}
for x in XS + [y for y in VARS if y == 'Xnull']:
    U = [r for r in rows['unit'] if r['variant'] == x]
    if not U: continue
    pv = collections.defaultdict(list)
    for r in U: pv[r['video']].append(r)
    res = dict(n_units=len(U), n_units_per_video_median=float(np.median([len(pv[v]) for v in pv])))
    for key in ('ov10', 'ov25', 'ov10v', 'ov25v', 'ov10va', 'ov25va', 'rho', 'rho_v', 'share_unit', 'share_long', 'share_sink', 'share_self', 'attr_cv', 'use_cv'):
        med = np.array([np.median([r[key] for r in pv[v]]) for v in vids if v in pv])
        res[key] = dict(median_over_videos=float(np.median(med)), min=float(med.min()), max=float(med.max()), mean_pooled=float(np.mean([r[key] for r in U])))
    ov[x] = res
    print(f'[overlap {x}] units {len(U)}; per-video median, then median over videos (min-max): ' +
          '; '.join(f"{k} {res[k]['median_over_videos']:.3f} ({res[k]['min']:.3f}-{res[k]['max']:.3f})" for k in ('ov10', 'ov25', 'ov10v', 'ov25v', 'rho', 'rho_v')))
    print(f'   caption attention shares (median over videos): unit {res["share_unit"]["median_over_videos"]:.3f}, long-term {res["share_long"]["median_over_videos"]:.3f}, '
          f'sink {res["share_sink"]["median_over_videos"]:.3f}, caption itself {res["share_self"]["median_over_videos"]:.3f}')
out['overlap'] = ov
# ---- (2) evidence retention and (3) accuracy
qr = collections.defaultdict(dict)
for r in rows['q']: qr[r['variant']][r['id']] = r
ids = sorted(qr[VARS[0]]); assert all(set(qr[x]) == set(ids) for x in VARS)
task = {i: qr[VARS[0]][i]['task'] for i in ids}; vid = {i: qr[VARS[0]][i]['video'] for i in ids}
GROUPS = collections.OrderedDict([('event+summary', {'event understanding', 'summarization'})] + [(t, {t}) for t in sorted(set(task.values()))] + [('all', set(task.values()))])
ret = {}; acc = {}
pairs = [(x, 'A') for x in XS] + [(x, 'C') for x in XS if 'C' in VARS] + ([('C', 'A')] if 'C' in VARS else []) + ([('Xhr', 'Xold')] if set(XS) == {'Xold', 'Xhr'} else [])
for g, ts in GROUPS.items():
    I = [i for i in ids if task[i] in ts]; vv = [vid[i] for i in I]
    ret[g] = dict(n=len(I), n_videos=len(set(vv)), ev_total_sum=int(sum(qr['A'][i]['ev_total'] for i in I)))
    for m in ('ev_kept', 'ev_kept_store', 'ev_kept_exp'):
        ret[g][m] = {x: int(sum(qr[x][i][m] for i in I)) for x in VARS}
        for a, b in pairs:
            ret[g][f'{m}:{a}/{b}-1'] = boot_ratio(np.array([qr[a][i][m] for i in I], float), np.array([qr[b][i][m] for i in I], float), vv)
    for a, b in pairs:
        da = np.array([qr[a][i]['ev_kept'] for i in I]); db = np.array([qr[b][i]['ev_kept'] for i in I])
        ret[g][f'n_more:{a}>{b}'] = int((da > db).sum()); ret[g][f'n_less:{a}<{b}'] = int((da < db).sum())
    acc[g] = dict(n=len(I), **{x: float(np.mean([qr[x][i]['correct'] for i in I])) for x in VARS})
    for a, b in pairs:
        ca = [qr[a][i]['correct'] for i in I]; cb = [qr[b][i]['correct'] for i in I]
        acc[g][f'{a}-{b}'] = boot_diff(ca, cb, vv); acc[g][f'only:{a}/{b}'] = [int(sum(p and not q for p, q in zip(ca, cb))), int(sum(q and not p for p, q in zip(ca, cb)))]
out['retention'] = ret; out['accuracy'] = acc
print('\n[evidence retention] kept visual tokens in the evidence span at answer time (sum over questions); ratio-of-sums change, 95% CI over videos')
for g in GROUPS:
    r = ret[g]; s = f"  {g:28s} n={r['n']:3d} span total {r['ev_total_sum']:8d} kept " + ' '.join(f"{x} {r['ev_kept'][x]}" for x in VARS)
    print(s)
    for a, b in pairs:
        e = r[f'ev_kept:{a}/{b}-1']; es = r[f'ev_kept_store:{a}/{b}-1']; ee = r[f'ev_kept_exp:{a}/{b}-1']
        print(f"      {a}/{b}-1: real {100*e[0]:+.1f}% [{100*e[1]:+.1f}, {100*e[2]:+.1f}]  store-only {100*es[0]:+.1f}%  count-expanded {100*ee[0]:+.1f}%   "
              f"questions more/less {r[f'n_more:{a}>{b}']}/{r[f'n_less:{a}<{b}']}")
print('\n[accuracy, exploratory]')
for g in GROUPS:
    a_ = acc[g]; print(f"  {g:28s} n={a_['n']:3d} " + ' '.join(f"{x} {100*a_[x]:.1f}" for x in VARS) + '  ' +
                       '  '.join(f"{a}-{b} {100*a_[f'{a}-{b}'][0]:+.1f} [{100*a_[f'{a}-{b}'][1]:+.1f},{100*a_[f'{a}-{b}'][2]:+.1f}] ({a_[f'only:{a}/{b}'][0]}/{a_[f'only:{a}/{b}'][1]})" for a, b in pairs))
# ---- store temporal spread at video end
spread = {x: np.mean([np.array(vrow[(v, x)]['store_vis_by_decile'] or [0] * 10) / max(1, sum(vrow[(v, x)]['store_vis_by_decile'] or [0])) for v in vids], 0).round(3).tolist() for x in VARS}
out['store_share_by_decile'] = spread
print('\n[store visual tokens by video decile at the end, mean share over videos]')
for x in VARS: print(f'  {x:6s}', spread[x])
# ---- cost
cost = {}
secv = sum(vrow[(v, VARS[0])]['chunks'] for v in vids)
for x in VARS:
    cost[x] = dict(sec_per_chunk_mean=float(np.mean([vrow[(v, x)]['sec_per_chunk'] for v in vids])),
                   attr_sec_per_video_s=sum(vrow[(v, x)]['sec_attr'] for v in vids) / secv, n_attr=sum(vrow[(v, x)]['n_attr'] for v in vids),
                   max_unreleased_pending=max(vrow[(v, x)]['max_unreleased_pending'] for v in vids), n_unit_incomplete=sum(vrow[(v, x)]['n_unit_incomplete'] for v in vids),
                   mem_GB_max=max(vrow[(v, x)]['mem_GB'] for v in vids))
for name, d in (('old', 'lvb_cap'), ('hr', 'lvb_cap_hr')):
    cj = [json.load(open(f'{MS}/{d}/{v}.json')) for v in vids]
    cost[f'caption_{name}'] = dict(batched_sec_per_video_s=float(np.mean([c.get('sec_per_chunk_batched', np.nan) for c in cj])) / 16.0,
                                   single_latency_s_median=float(np.median([t for c in cj for t in c.get('sec_latency_single', [])] or [np.nan])),
                                   tokens_mean=float(np.mean([t for c in cj for t in c.get('n_tokens', [])] or [np.nan])))
out['cost'] = cost; out['video_seconds'] = secv
print('\n[cost] stream seconds of video:', secv)
for k_, c_ in cost.items(): print(' ', k_, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in c_.items()})
# ---- verdict
ver = {}
for x in XS:
    o = ov[x]['ov10']['median_over_videos']; e = ret['event+summary'][f'ev_kept:{x}/A-1']
    c1 = bool(o > 0.80); c2 = bool(e[0] < 0.10)
    ver[x] = dict(overlap10_median=o, overlap_close=c1, retention_change=e, retention_close=c2, closed=bool(c1 or c2))
    if 'C' in VARS:
        cA = ret['event+summary']['ev_kept:C/A-1']; xC = ret['event+summary'][f'ev_kept:{x}/C-1']
        ver[x].update(control_C_over_A=cA, X_over_C=xC)
        print(f'   (not part of the pre-registered rule) same hold + rank transform without captions, C/A-1 {100*cA[0]:+.1f}%; {x}/C-1 {100*xC[0]:+.1f}% [{100*xC[1]:+.1f}, {100*xC[2]:+.1f}]')
    print(f'\n[verdict {x}] overlap top10% median over videos {o:.3f} (>0.80 closes: {c1}); event+summary retention change vs A {100*e[0]:+.1f}% '
          f'[{100*e[1]:+.1f}, {100*e[2]:+.1f}] (<+10% closes: {c2}) -> {"closed" if c1 or c2 else "not closed"}')
if bad: print('WARNING: integrity check failed for', bad, '- verdict not trustworthy')
ver['integrity_ok'] = not bad
ver['card4_closed'] = all(ver[x]['closed'] for x in XS) if XS else None
print('card 4 closed:', ver['card4_closed'])
out['verdict'] = ver
if OUTJ: json.dump(out, open(OUTJ + '.tmp', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)); os.replace(OUTJ + '.tmp', OUTJ)
