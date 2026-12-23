"""gemma-3 analysis (CPU, numpy only). Usage: python an_gemma3r.py <results dir>
Questions: does the PR #14 two-pass read raise accuracy on Gemma 4, and does it raise it more on the Later-Use store than on a Random store?
Accuracy: original option order and mean of the cyclic orders. 95% CI: video-level bootstrap (10,000 draws, seed 0). Both stores come from the same job.
Rules, written before any run (raw read, mean of 4 orders; full set only, the 20-video subset decides nothing):
  G0 works on our store:       raw - plain on ours, CI above 0.
  G1 works on a Random store:  raw - plain on rand, CI above 0.
  G2 more on our store:        gain(ours) - gain(rand), CI above 0."""
import sys, json, glob, numpy as np
D = sys.argv[1]; Q, V = [], []
for f in sorted(glob.glob(f'{D}/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (Q if r['kind'] == 'q' else V).append(r)
assert Q, 'no results in ' + D
vids = sorted({q['video'] for q in Q}); vi = np.array([vids.index(q['video']) for q in Q]); nv = len(vids); IDX = np.random.default_rng(0).integers(0, nv, size=(10000, nv)); CNT = np.bincount(vi, minlength=nv).astype(float)
def ci(x):
    b = np.bincount(vi, weights=x, minlength=nv)[IDX].sum(1) / CNT[IDX].sum(1); return 100 * x.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)
F = lambda t: '%+.1f [%+.1f, %+.1f]' % t
names = {k.split('@')[0] for q in Q for k in q['lg']}; STORES = [s for s in ('ours', 'rand', 'recent') if s in names]; ARMS = ['raw', 'raw_nogate', 'sub', 'sub_ts', 'other']
def acc(nm):
    o0 = np.zeros(len(Q)); m4 = np.zeros(len(Q))
    for i, q in enumerate(Q):
        n = q['n']; key = nm if f'{nm}@o0' in q['lg'] else nm.split('.')[0]   # a video with one question has no 'other' read: plain, so its difference is 0
        c = [float(int(np.argmax(q['lg'][f'{key}@o{k}'])) == (q['gt'] - k) % n) for k in range(min(n, 4))]; o0[i] = c[0]; m4[i] = np.mean(c)
    return o0, m4
A = {nm: acc(nm) for s in STORES for nm in [s] + [f'{s}.{a}' for a in ARMS]}
full = len(Q) == 1549
print(f'# gemma-3 {D}: {nv} videos, {len(Q)} questions; full LVBench: {full}; first-video checks recorded: {sum(1 for v in V if v.get("checks"))}')
for s in STORES:
    ri = [v['read'][s] for v in V]; pe = sum(r['probe_eq'] for r in ri); pn = sum(r['probe_n'] for r in ri); po = sum(r['prefix_ok'] for r in ri)
    print(f'{s}: judge layers {sorted({tuple(r["judge"]) for r in ri})}; probe read = plain read {pe}/{pn}; suffix split ok {po}/{pn}; videos bypassed {sum(bool(r.get("bypass")) for r in ri)}; cr_scale min {min(r["cr_scale"] for r in ri)}')
print('\n| read |' + ''.join(f' {s}, original | {s}, mean of orders |' for s in STORES) + '\n|---|' + '---|---|' * len(STORES))
for a in ['plain'] + ARMS:
    print(f'| {a} |' + ''.join(' %.1f | %.1f |' % tuple(100 * A[s if a == 'plain' else f'{s}.{a}'][k].mean() for k in (0, 1)) for s in STORES))
print('\n| store | difference | original order | flips + / - | mean of orders |\n|---|---|---|---|---|'); G = {}
for s in STORES:
    for x, y in [(a, 'plain') for a in ARMS] + [('sub', 'raw'), ('raw', 'raw_nogate'), ('sub', 'other')]:
        a_ = A[f'{s}.{x}']; b_ = A[s if y == 'plain' else f'{s}.{y}']; d = [a_[k] - b_[k] for k in (0, 1)]
        if y == 'other': h_ = np.array([f'{s}.other@o0' in q['lg'] for q in Q]); d = [d_ * h_ for d_ in d]   # one-question videos have no control read
        if y == 'plain': G[(s, x)] = d
        print(f'| {s} | {x} - {y} | {F(ci(d[0]))} | {int((d[0] > 0).sum())} / {int((d[0] < 0).sum())} | {F(ci(d[1]))} |')
if {'ours', 'rand'} <= set(STORES):
    print(f"\nplain read, ours - rand: original {F(ci(A['ours'][0] - A['rand'][0]))}, mean of orders {F(ci(A['ours'][1] - A['rand'][1]))}\n\n| read | gain(ours) - gain(rand), original | mean of orders |\n|---|---|---|")
    for a in ARMS: print(f"| {a} | {F(ci(G[('ours', a)][0] - G[('rand', a)][0]))} | {F(ci(G[('ours', a)][1] - G[('rand', a)][1]))} |")
    g0, g1 = ci(G[('ours', 'raw')][1])[1] > 0, ci(G[('rand', 'raw')][1])[1] > 0; g2 = ci(G[('ours', 'raw')][1] - G[('rand', 'raw')][1])[1] > 0
    print(f'\nRules (raw read, mean of orders): G0 {g0} | G1 {g1} | G2 {g2}')
    print('Reading:', 'SUBSET, decides nothing; look at the checks, the direction and the evidence table' if not full else 'works on Gemma, with a larger gain on the Later-Use store' if (g0 and g2) else 'no measurable gain on our store; the difference comes from a loss on the Random store' if g2 else 'works on Gemma, but as a read that any store gets' if (g0 or g1) else 'no measurable gain on Gemma')
print('\nEvidence (offline): attention on the evidence seconds / stored entries there, median over questions (span <= 120 s, original order; 1 = no better than chance)\n| store | layer | raw | sub | raw > 1 | n |\n|---|---|---|---|---|---|')
for s in STORES:
    E = [q['meta'][s].get('enrich') or {} for q in Q if s in q['meta']]
    for li in sorted({k for e in E for k in e}, key=int):
        x = np.array([e[li] for e in E if e.get(li)])
        if len(x): print(f'| {s} | {li} | {np.median(x[:, 0]):.2f} | {np.median(x[:, 1]):.2f} | {np.mean(x[:, 0] > 1):.2f} | {len(x)} |')
print('\nBias strength (logits, original order): ' + '; '.join(f'{s}.{a} {np.mean([b[0] for b in B]):.2f}..{np.mean([b[1] for b in B]):.2f}' for s in STORES for a in ARMS for B in [[(q['meta'][s][a + '_bias']['bmin'], q['meta'][s][a + '_bias']['bmax']) for q in Q if a + '_bias' in q['meta'].get(s, {})]] if B))
print(f"\nGPU time (per-video totals): {sum(v['total'] for v in V) / 3600:.2f} h; peak {max(v['gb_peak'] for v in V)} GB; GPUs {sorted({v['gpu'] for v in V})}; jobs {sorted({str(v['job']) for v in V})}")
