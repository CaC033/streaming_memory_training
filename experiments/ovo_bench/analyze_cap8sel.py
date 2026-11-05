"""ovo-10 analysis. Usage: python analyze_cap8sel.py <outdir> [summary.json] [expected_n_videos]
Reads <outdir>/v/<video>.jsonl (written atomically by ovo_stream12.py, last row kind='vdone'). Variants A (store A), C (hold + rank, no caption),
X (mixed later-use rank + 8-s caption attribution rank), optional Xnull (smoke).
Pre-registered (written in reports/10_* before the formal jobs):
  primary: event understanding questions, accuracy X - C >= +2.0 points and the 95% CI lower bound (bootstrap over videos, 2,000 draws, seed 0) > 0
           -> pass (the caption signal helps); otherwise the direction 'self-caption as write signal' is closed.
  extra:   all questions, accuracy X - A point estimate >= -1.0 point; if below, a pass is marked 'with a cost'.
Also reported: C - A, per-type X - C / X - A / C - A, evidence-span kept visual tokens (as ovo-09), store share of the last 10% of the video,
per-question flips, extra compute (caption generation + attribution, seconds per video second, against the visual stream)."""
import sys, os, glob, json, collections
import numpy as np
D = sys.argv[1]; OUTJ = sys.argv[2] if len(sys.argv) > 2 else None; NEXP = int(sys.argv[3]) if len(sys.argv) > 3 else None
MS = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results'; CAPDIR = 'lvb_cap8'; UNIT = 8.0
rows = collections.defaultdict(list); vids = []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    rs = [json.loads(l) for l in open(f)]
    assert rs[-1]['kind'] == 'vdone', f
    vids.append(rs[-1]['video'])
    for r in rs: rows[r['kind']].append(r)
VARS = rows['vdone'][0]['variants']; assert all(r['variants'] == VARS for r in rows['vdone'])
XS = [x for x in VARS if x == 'X']
print('videos', len(vids), 'variants', VARS, '(expected videos: %s)' % NEXP)
out = dict(videos=vids, variants=VARS, n_videos=len(vids), complete=(NEXP is None or len(vids) == NEXP))
if NEXP is not None and len(vids) != NEXP: print('WARNING: incomplete run, %d of %d videos - all numbers provisional' % (len(vids), NEXP))
vrow = {(r['video'], r['variant']): r for r in rows['video']}
bad = [v for v in vids if len({vrow[(v, x)]['rng_end'] for x in VARS}) != 1 or len({vrow[(v, x)]['gpu'] for x in VARS}) != 1]
print('videos with differing rng_end or gpu across variants:', bad); out['integrity_bad'] = bad
out['gpus'] = dict(collections.Counter(vrow[(v, VARS[0])]['gpu'] for v in vids))
out['jobs'] = sorted({vrow[(v, VARS[0])]['job'] for v in vids})
NB = 2000; vix = {v: i for i, v in enumerate(vids)}
def boot_ratio(num, den, vid):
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
# ---- overlap (descriptive, as ovo-09)
ov = {}
for x in [y for y in VARS if y in ('X', 'Xnull')]:
    U = [r for r in rows['unit'] if r['variant'] == x]
    if not U: continue
    pv = collections.defaultdict(list)
    for r in U: pv[r['video']].append(r)
    res = dict(n_units=len(U), n_units_per_video_median=float(np.median([len(pv[v]) for v in pv])))
    for key in ('ov10', 'ov25', 'ov10v', 'ov25v', 'rho', 'rho_v', 'share_unit', 'share_long', 'share_sink', 'share_self', 'attr_cv', 'use_cv'):
        med = np.array([np.median([r[key] for r in pv[v]]) for v in vids if v in pv])
        res[key] = dict(median_over_videos=float(np.median(med)), min=float(med.min()), max=float(med.max()), mean_pooled=float(np.mean([r[key] for r in U])))
    ov[x] = res
    print(f'[overlap {x}] units {len(U)}: ' + '; '.join(f"{k} {res[k]['median_over_videos']:.3f} ({res[k]['min']:.3f}-{res[k]['max']:.3f})" for k in ('ov10', 'ov25', 'rho')) +
          f"; caption attention shares unit {res['share_unit']['median_over_videos']:.3f} long-term {res['share_long']['median_over_videos']:.3f} "
          f"sink {res['share_sink']['median_over_videos']:.3f} self {res['share_self']['median_over_videos']:.3f}")
out['overlap'] = ov
# ---- accuracy and evidence retention
qr = collections.defaultdict(dict)
for r in rows['q']: qr[r['variant']][r['id']] = r
ids = sorted(qr[VARS[0]]); assert all(set(qr[x]) == set(ids) for x in VARS)
task = {i: qr[VARS[0]][i]['task'] for i in ids}; vid = {i: qr[VARS[0]][i]['video'] for i in ids}
GROUPS = collections.OrderedDict([('all', set(task.values()))] + [(t, {t}) for t in sorted(set(task.values()))] + [('event+summary', {'event understanding', 'summarization'})])
pairs = [p for p in (('X', 'C'), ('X', 'A'), ('C', 'A'), ('Xnull', 'C')) if p[0] in VARS and p[1] in VARS]
ret = {}; acc = {}
for g, ts in GROUPS.items():
    I = [i for i in ids if task[i] in ts]; vv = [vid[i] for i in I]
    IE = [i for i in I if qr[VARS[0]][i]['ev_kept'] is not None]; I_, vv_ = I, vv; I = IE; vv = [vid[i] for i in IE]   # retention: questions with an evidence span
    ret[g] = dict(n_no_evidence=len(I_) - len(IE), n=len(I), n_videos=len(set(vv)), ev_total_sum=int(sum(qr[VARS[0]][i]['ev_total'] for i in I)))
    for m in ('ev_kept', 'ev_kept_store', 'ev_kept_exp'):
        ret[g][m] = {x: int(sum(qr[x][i][m] for i in I)) for x in VARS}
        for a_, b_ in pairs:
            ret[g][f'{m}:{a_}/{b_}-1'] = boot_ratio(np.array([qr[a_][i][m] for i in I], float), np.array([qr[b_][i][m] for i in I], float), vv)
    for a_, b_ in pairs:
        da = np.array([qr[a_][i]['ev_kept'] for i in I]); db = np.array([qr[b_][i]['ev_kept'] for i in I])
        ret[g][f'n_more:{a_}>{b_}'] = int((da > db).sum()); ret[g][f'n_less:{a_}<{b_}'] = int((da < db).sum())
    I, vv = I_, vv_
    acc[g] = dict(n=len(I), n_videos=len(set(vv)), **{x: float(np.mean([qr[x][i]['correct'] for i in I])) for x in VARS})
    for a_, b_ in pairs:
        ca = [qr[a_][i]['correct'] for i in I]; cb = [qr[b_][i]['correct'] for i in I]
        acc[g][f'{a_}-{b_}'] = boot_diff(ca, cb, vv)
        acc[g][f'only:{a_}/{b_}'] = [int(sum(p and not q for p, q in zip(ca, cb))), int(sum(q and not p for p, q in zip(ca, cb)))]
        acc[g][f'pred_differ:{a_}/{b_}'] = int(sum(qr[a_][i]['pred'] != qr[b_][i]['pred'] for i in I))
out['retention'] = ret; out['accuracy'] = acc
print('\n[accuracy] (paired differences in points, 95% CI over videos; (only a correct / only b correct); answers differ)')
for g in GROUPS:
    a_ = acc[g]; print(f"  {g:26s} n={a_['n']:4d} " + ' '.join(f"{x} {100*a_[x]:.1f}" for x in VARS) + '  ' +
                       '  '.join(f"{p}-{q} {100*a_[f'{p}-{q}'][0]:+.1f} [{100*a_[f'{p}-{q}'][1]:+.1f},{100*a_[f'{p}-{q}'][2]:+.1f}] ({a_[f'only:{p}/{q}'][0]}/{a_[f'only:{p}/{q}'][1]}; {a_[f'pred_differ:{p}/{q}']})" for p, q in pairs))
print('\n[evidence retention] kept visual tokens in the evidence span at answer time (sum over questions); ratio-of-sums change, 95% CI over videos')
for g in GROUPS:
    r = ret[g]; print(f"  {g:26s} n={r['n']:4d} span total {r['ev_total_sum']:9d} kept " + ' '.join(f"{x} {r['ev_kept'][x]}" for x in VARS))
    for p, q in pairs:
        e = r[f'ev_kept:{p}/{q}-1']; es = r[f'ev_kept_store:{p}/{q}-1']; ee = r[f'ev_kept_exp:{p}/{q}-1']
        print(f"      {p}/{q}-1: real {100*e[0]:+.1f}% [{100*e[1]:+.1f}, {100*e[2]:+.1f}]  store-only {100*es[0]:+.1f}%  count-expanded {100*ee[0]:+.1f}%  "
              f"questions more/less {r[f'n_more:{p}>{q}']}/{r[f'n_less:{p}<{q}']}")
spread = {x: np.mean([np.array(vrow[(v, x)]['store_vis_by_decile'] or [0] * 10) / max(1, sum(vrow[(v, x)]['store_vis_by_decile'] or [0])) for v in vids], 0).round(4).tolist() for x in VARS}
out['store_share_by_decile'] = spread
print('\n[store visual tokens by video decile at the end, mean share over videos]')
for x in VARS: print(f'  {x:6s} last decile {spread[x][-1]:.3f}  all', spread[x])
# ---- cost
cost = {}; secv = sum(vrow[(v, VARS[0])]['chunks'] for v in vids)
for x in VARS:
    cost[x] = dict(stream_sec_per_video_s=sum(vrow[(v, x)]['sec_stream'] for v in vids) / secv,
                   attr_sec_per_video_s=sum(vrow[(v, x)]['sec_attr'] for v in vids) / secv, n_attr=sum(vrow[(v, x)]['n_attr'] for v in vids),
                   max_unreleased_pending=max(vrow[(v, x)]['max_unreleased_pending'] for v in vids),
                   n_videos_with_pending=sum(vrow[(v, x)]['max_unreleased_pending'] > 0 for v in vids),
                   n_unit_incomplete=sum(vrow[(v, x)]['n_unit_incomplete'] for v in vids), mem_GB_max=max(vrow[(v, x)]['mem_GB'] for v in vids))
cj = {v: json.load(open(f'{MS}/{CAPDIR}/{v}.json')) for v in vids}
assert all(c.get('unit_sec') == 8 for c in cj.values())
tb = sum(c['sec_batched'] for c in cj.values()); nb = sum(c['n_batched'] for c in cj.values()); ts = sum(c['sec_single'] for c in cj.values())
cov = sum(c['chunk_times'][-1][1] for c in cj.values())
cost['caption_8s'] = dict(batched_sec_per_video_s=tb / max(1, nb) / UNIT, all_gen_sec_per_video_s=(tb + ts) / cov,
                          single_latency_s_median=float(np.median([t for c in cj.values() for t in c['sec_latency_single']])),
                          tokens_mean=float(np.mean([t for c in cj.values() for t in c['n_tokens']])), tokens_max=int(max(t for c in cj.values() for t in c['n_tokens'])),
                          n_units=sum(len(c['captions']) for c in cj.values()), gen_gpu_hours=(tb + ts + sum(c['sec_decode'] for c in cj.values())) / 3600,
                          gpus=dict(collections.Counter(c['gpu'] for c in cj.values())))
cost['extra_X_over_A_sec_per_video_s'] = cost['X']['stream_sec_per_video_s'] - cost['A']['stream_sec_per_video_s'] if 'X' in VARS else None
out['cost'] = cost; out['video_seconds'] = secv
print('\n[cost] stream seconds of video:', secv)
for k_, c_ in cost.items(): print(' ', k_, c_ if not isinstance(c_, dict) else {a: (round(b, 5) if isinstance(b, float) else b) for a, b in c_.items()})
# ---- verdict (pre-registered)
hold_bad = {x: cost[x]['n_videos_with_pending'] for x in VARS if x != 'A' and cost[x]['n_videos_with_pending'] > 0}
cover = {v: vrow[(v, VARS[0])]['caption_cover'] for v in vids}; low_cover = {v: c for v, c in cover.items() if c < 0.995}
print('caption cover min %.4f; videos below 0.995: %s' % (min(cover.values()), low_cover))
ver = dict(integrity_ok=not bad, complete=out['complete'], hold_empty=not hold_bad, hold_bad=hold_bad, caption_cover_min=min(cover.values()), low_cover=low_cover)
if hold_bad: print('WARNING: hold not empty for', hold_bad, '- the 8-s design assumption failed in these streams; verdict not trustworthy')
if 'X' in VARS and 'C' in VARS and 'event understanding' in acc:
    e = acc['event understanding']['X-C']; xa = acc['all']['X-A']
    primary = bool(e[0] >= 0.02 and e[1] > 0); cost_ok = bool(xa[0] >= -0.01)
    ver.update(event_X_minus_C=e, primary_pass=primary, all_X_minus_A=xa, extra_gate_ok=cost_ok,
               result=('pass' + ('' if cost_ok else ' (with a cost)')) if primary else 'closed')
    print(f"\n[verdict] event understanding X-C {100*e[0]:+.1f} [{100*e[1]:+.1f}, {100*e[2]:+.1f}] (needs >= +2.0 and lower > 0): {'PASS' if primary else 'not met'}; "
          f"all X-A {100*xa[0]:+.1f} (needs >= -1.0): {'ok' if cost_ok else 'below'} -> {ver['result']}")
if bad: print('WARNING: integrity check failed for', bad, '- verdict not trustworthy')
out['verdict'] = ver
if OUTJ: json.dump(out, open(OUTJ + '.tmp', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)); os.replace(OUTJ + '.tmp', OUTJ)
