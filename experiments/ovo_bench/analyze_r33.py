"""analyze_r33.py (ovo-33): premise statistics for the prediction ledger (ideation run 12, card 6). CPU only.
(a) came-true rate (own prediction, P(yes) > 0.5) per video and pooled; validity: own minus shuffled came-true rate (bootstrap over videos)
(b) per video: mean over evidence questions of (share of the question's evidence span inside came-true events) minus came-true events' share
    of judged time; averaged over videos; bootstrap over videos (2000). Only judged events (k >= 1) count; questions whose evidence lies
    outside judged events are dropped (counted). Secondary: question-pooled version, P(yes)-weighted version, same statistic with the
    shuffled judge, per-video table, Yes/No mass, length-cap rate, example predictions."""
import json, os, sys, glob, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
PD = sys.argv[1] if len(sys.argv) > 1 else f'{B}/results/r33/pred'
OUT = sys.argv[2] if len(sys.argv) > 2 else f'{B}/results/r33/analysis_r33'
NB = 2000; rng = np.random.default_rng(0)
Q = [json.loads(l) for l in open(f'{B}/data/lvb_full_stream.jsonl')]
vids = sorted(os.path.basename(p)[:-5] for p in glob.glob(f'{PD}/*.done'))
def rows(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
V = {}
for v in vids:
    own = sorted(rows(f'{PD}/{v}.jsonl'), key=lambda r: r['k']); sh = {r['k']: r for r in rows(f'{PD}/{v}_shuf.jsonl')}
    J = [r for r in own if 'judge_own' in r]
    assert [r['k'] for r in own] == list(range(len(own))) and len(J) == len(own) - 1, v
    ev = [(r['a'], r['b']) for r in J]; dur = np.array([b - a for a, b in ev], float)
    py = np.array([r['judge_own']['p_yes'] for r in J]); ps = np.array([sh[r['k']]['judge_shuf']['p_yes'] if r['k'] in sh else np.nan for r in J])
    ct = py > 0.5; cs = ps > 0.5
    share = float(dur[ct].sum() / dur.sum()); share_s = float(dur[cs].sum() / dur.sum())
    pyw = float((py * dur).sum() / dur.sum())
    fr, frs, frp, nq_drop = [], [], [], 0
    for x in Q:
        if x['video_rel'] != v or x.get('ev_a') is None or x.get('ev_b') is None: continue
        lo, hi = sorted([float(x['ev_a']), float(x['ev_b'])])
        if hi - lo < 1e-9:
            w = np.array([1.0 if a <= lo < b else 0.0 for a, b in ev])
        else:
            w = np.array([max(0.0, min(hi, b) - max(lo, a)) for a, b in ev])
        if w.sum() <= 0: nq_drop += 1; continue
        w = w / w.sum(); fr.append(float(w[ct].sum())); frs.append(float(w[cs].sum())); frp.append(float((w * py).sum()))
    V[v] = dict(n_ev=len(J), n_true=int(ct.sum()), n_true_shuf=int(cs.sum()), n_shuf=int((~np.isnan(ps)).sum()), rate=float(ct.mean()), rate_shuf=float(cs.mean()),
                share=share, share_shuf=share_s, n_q=len(fr), n_q_drop=nq_drop, ev_in_true=float(np.mean(fr)) if fr else np.nan,
                b=float(np.mean(fr) - share) if fr else np.nan, b_shuf=float(np.mean(frs) - share_s) if fr else np.nan,
                b_prob=float(np.mean(frp) - pyw) if fr else np.nan, fr=fr, sh=[share] * len(fr),
                mass=float(np.mean([r['judge_own']['mass'] for r in J])), mean_py=float(py.mean()), mean_ps=float(np.nanmean(ps)),
                hit=float(np.mean([r.get('pred_hit', False) for r in own if r.get('pred') is not None])), dur_s=own[-1]['dur'])
vs = list(V)
def pooled(sel, key_n, key_d): return sum(V[v][key_n] for v in sel) / sum(V[v][key_d] for v in sel)
def stat_all(sel):
    ro = pooled(sel, 'n_true', 'n_ev'); rs = pooled(sel, 'n_true_shuf', 'n_shuf')
    bb = [V[v]['b'] for v in sel if not np.isnan(V[v]['b'])]
    bs = [V[v]['b_shuf'] for v in sel if not np.isnan(V[v]['b_shuf'])]
    bp = [V[v]['b_prob'] for v in sel if not np.isnan(V[v]['b_prob'])]
    fq = sum((V[v]['fr'] for v in sel), []); sq = sum((V[v]['sh'] for v in sel), [])
    return dict(rate=ro, rate_mean_v=float(np.mean([V[v]['rate'] for v in sel])), rate_shuf=rs, own_minus_shuf=ro - rs,
                b=float(np.mean(bb)) if bb else np.nan, b_qpooled=float(np.mean(fq) - np.mean(sq)) if fq else np.nan, b_prob=float(np.mean(bp)) if bp else np.nan, b_shuf=float(np.mean(bs)) if bs else np.nan)
pt = stat_all(vs); BS = {k: [] for k in pt}
for _ in range(NB):
    sel = [vs[i] for i in rng.integers(0, len(vs), len(vs))]
    for k, val in stat_all(sel).items(): BS[k].append(val)
ci = {k: (float(np.nanpercentile(BS[k], 2.5)), float(np.nanpercentile(BS[k], 97.5))) for k in pt}
kill_rate = not (0.2 <= pt['rate'] <= 0.8); kill_valid = pt['own_minus_shuf'] < 0.15; kill_b = abs(pt['b']) < 0.10; reversed_ = pt['b'] <= -0.10
L = []
L.append(f'videos {len(vs)}; judged events {sum(V[v]["n_ev"] for v in vs)}; evidence questions used {sum(V[v]["n_q"] for v in vs)}, dropped (evidence outside judged events) {sum(V[v]["n_q_drop"] for v in vs)}')
for k in pt: L.append(f'{k}: {pt[k]:+.3f} [{ci[k][0]:+.3f}, {ci[k][1]:+.3f}]')
L.append(f'KILL came-true rate outside [0.2,0.8]: {kill_rate}; KILL own-minus-shuffled < 0.15 (invalid premise): {kill_valid}; KILL |b| < 0.10: {kill_b}; reversed weighting (b <= -0.10): {reversed_}')
L.append('\n| video | dur s | judged events | came true | rate | shuffled rate | came-true time share | evidence q | evidence in came-true | b | b (shuffled judge) | P(yes) mean | Yes/No mass | length cap |')
L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for v in vs:
    d = V[v]; L.append(f"| {v} | {d['dur_s']:.0f} | {d['n_ev']} | {d['n_true']} | {d['rate']:.3f} | {d['rate_shuf']:.3f} | {d['share']:.3f} | {d['n_q']} | {d['ev_in_true']:.3f} | {d['b']:+.3f} | {d['b_shuf']:+.3f} | {d['mean_py']:.3f} | {d['mass']:.3f} | {d['hit']:.3f} |")
# P(yes) histogram and examples
allp = np.concatenate([[r['judge_own']['p_yes'] for r in rows(f'{PD}/{v}.jsonl') if 'judge_own' in r] for v in vs])
alls = np.concatenate([[r['judge_shuf']['p_yes'] for r in rows(f'{PD}/{v}_shuf.jsonl')] for v in vs])
h1, e1 = np.histogram(allp, bins=10, range=(0, 1)); h2, _ = np.histogram(alls, bins=10, range=(0, 1))
L.append('\nP(yes) histogram, bins of 0.1: own ' + ' '.join(map(str, h1)) + ' | shuffled ' + ' '.join(map(str, h2)))
L.append(f'mean P(yes) own {allp.mean():.3f}, shuffled {alls.mean():.3f}; median own {np.median(allp):.3f}, shuffled {np.median(alls):.3f}')
L.append('\nexample predictions (first video, events 1-8; prediction written at end of event k-1, judged on event k):')
ex = rows(f'{PD}/{vs[0]}.jsonl')
for r in ex[1:9]: L.append(f"  [{r['a']}-{r['b']} s] pred: {ex[r['k'] - 1]['pred']!r} -> P(yes) {r['judge_own']['p_yes']:.3f}")
txt = '\n'.join(L); print(txt)
open(OUT + '.txt', 'w').write(txt + '\n')
json.dump(dict(point=pt, ci=ci, per_video={v: {k: val for k, val in V[v].items() if k not in ('fr', 'sh')} for v in vs},
               kill=dict(rate=kill_rate, validity=kill_valid, b=kill_b, reversed=reversed_)), open(OUT + '.json', 'w'), indent=1)

