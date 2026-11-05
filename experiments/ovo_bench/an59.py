"""ovo-59 stage-1 analysis: per-set accuracy for each condition, paired differences with a video-cluster bootstrap (2,000 draws)."""
import json, sys, numpy as np, pandas as pd
f = sys.argv[1] if len(sys.argv) > 1 else 'results/r59/eval.jsonl'
rows = []
for l in open(f):
    r = json.loads(l)
    for s, xs in r['sets'].items():
        for i, x in enumerate(xs):
            for cn, lp in x['lp'].items():
                lp = np.array(lp); m = lp[x['c']] - np.max(np.delete(lp, x['c']))
                rows.append(dict(video=r['video'], set=s, i=i, t=x['t'], type=x['type'], latest=x['latest'], cond=cn, acc=int(np.argmax(lp) == x['c']), margin=m, pc=float(np.exp(lp[x['c']]))))
d = pd.DataFrame(rows)
W = d.pivot_table(index=['video', 'set', 'i', 'type', 'latest'], columns='cond', values='acc').reset_index()
M = d.pivot_table(index=['video', 'set', 'i'], columns='cond', values='margin').reset_index()
rng = np.random.default_rng(0)
def boot(sub, a, b, B=2000):
    g = sub.groupby('video'); vs = list(g.groups); s = np.array([(x[a] - x[b]).sum() for _, x in g]); n = np.array([len(x) for _, x in g])
    if len(vs) < 2: return (s.sum() / n.sum(), np.nan, np.nan)
    idx = rng.integers(0, len(vs), (B, len(vs))); bs = s[idx].sum(1) / n[idx].sum(1)
    return (s.sum() / n.sum(), *np.percentile(bs, [2.5, 97.5]))
out = {}
conds = [c for c in ['none', 'own', 'other', 'fab', 'shuf'] if c in W.columns]
for s in ['R', 'N', 'T']:
    sub = W[W['set'] == s].dropna(subset=conds); out[s] = dict(n=len(sub), videos=sub['video'].nunique(), acc={c: round(sub[c].mean(), 4) for c in conds})
    for a, b in [('own', 'other'), ('own', 'none'), ('own', 'shuf'), ('own', 'fab'), ('other', 'none'), ('fab', 'none'), ('shuf', 'none')]:
        if a in conds and b in conds: out[s][f'{a}-{b}'] = [round(x, 4) for x in boot(sub, a, b)]
    if 'other' in conds:
        tab = pd.crosstab(sub['own'], sub['other']); out[s]['own_vs_other_2x2'] = {f'own{i}_other{j}': int(tab.loc[i, j]) if i in tab.index and j in tab.columns else 0 for i in (0, 1) for j in (0, 1)}
    msub = M[M['set'] == s].dropna(subset=conds); out[s]['margin_mean'] = {c: round(msub[c].mean(), 3) for c in conds}
    if 'other' in conds: out[s]['margin_own-other'] = [round(x, 3) for x in boot(msub, 'own', 'other')]
    out[s]['by_latest'] = {int(k): {c: round(g[c].mean(), 3) for c in conds} | {'n': len(g)} for k, g in sub.groupby('latest')}
    out[s]['by_type'] = {k: {c: round(g[c].mean(), 3) for c in conds} | {'n': len(g)} for k, g in sub.groupby('type') if len(g) >= 30}
pv = W[W['set'] == 'R'].groupby('video')[conds].mean().round(3); out['R_per_video'] = pv.to_dict('index')
print(json.dumps(out, indent=1))
