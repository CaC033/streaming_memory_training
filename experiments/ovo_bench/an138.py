"""ovo-138 analysis (CPU): segment-section attention of the full system's own read (separate softmax x 0.2), from results/r138/lvb.
Per (question, layer, query head, reading): ratio = mass on evidence groups / (n_ev / nG) (1 = uniform); top = argmax group is an evidence
group, chance = n_ev / nG; control = a contiguous block of n_ev non-evidence groups, RandomState(138000 + id); last-5 share = mass on the
last 5 groups / (5 / nG). Questions whose evidence covers all groups are dropped (counted). Right/wrong = own read correctness (o0).
Writes results/r138/an138_out.md."""
import os, json, glob, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r138/lvb'; OUT = f'{B}/results/r138'
vids = sorted(os.path.basename(f)[:-5] for f in glob.glob(f'{D}/*.json'))
R = []; Q = []; nall = 0
for v in vids:
    m = json.load(open(f'{D}/{v}.json')); PM = np.load(f'{D}/{v}.npz')['PM']; nG = m['nG']; RDS = m['reads']; L = m['layers']
    for qi, i in enumerate(m['qs']):
        x = m['q'][str(i)]; ev = sorted(set(x['ev_groups'])); k = len(ev); right = int(np.argmax(x['own']) == x['gt'])
        Q.append(dict(video=v, id=i, task=x['task'], right=right, n_ev=k, nG=nG, nq=x['n_tok'][0], no=x['n_tok'][1], nother=x['n_tok'][2]))
        if k >= nG: nall += 1; continue
        rs = np.random.RandomState(138000 + int(i)); ok = [s for s in range(nG - k + 1) if not set(range(s, s + k)) & set(ev)]
        ctrl = None
        if ok: s0 = ok[rs.randint(len(ok))]; ctrl = list(range(s0, s0 + k))
        for r, nm in enumerate(RDS):
            for j, li in enumerate(L):
                for h in range(PM.shape[3]):
                    p = PM[qi, r, j, h]; tot = p.sum(); top = int(np.argmax(p))
                    row = dict(video=v, id=i, read=nm, layer=li, head=h, right=right, task=x['task'], tot=tot, last5=p[-5:].sum() / tot / (5 / nG),
                               ratio=p[ev].sum() / tot / (k / nG), hit=int(top in ev), chance=k / nG, top_rel=top / (nG - 1))
                    if ctrl is not None: row.update(c_ratio=p[ctrl].sum() / tot / (k / nG), c_hit=int(top in ctrl))
                    R.append(row)
R = pd.DataFrame(R); Q = pd.DataFrame(Q)
out = []; P = out.append
P(f'# ovo-138 an138 output\n\nvideos {len(vids)}, questions {len(Q)}, own read right (o0) {int(Q.right.sum())}; questions with evidence in all groups (dropped) {nall}; '
  f'tokens per question (median): question {Q.nq.median():.0f}, options {Q.no.median():.0f}, other {Q.nother.median():.0f}\n')
def agg(d):
    return dict(n=len(d), med=d.ratio.median(), gmean=float(np.exp(np.log(d.ratio.clip(lower=1e-6)).mean())), hit=d.hit.mean(), ch=d.chance.mean(),
                hx=d.hit.mean() / d.chance.mean(), cmed=d.c_ratio.median(), chx=d.c_hit.mean() / d.chance.mean(), last5=d.last5.median(), toprel=d.top_rel.median())
NM = dict(last='answer position', all='all suffix tokens', q='question tokens', o='option tokens', qo='question+option tokens')
P('## 1. Per layer (8 heads pooled): evidence-group ratio median (geo-mean) | top-group hit / chance | random control: ratio median, hit/chance | last-5-groups ratio median | median relative position of the top group (0 = first, 1 = last)\n')
P('| reading | layer | n pairs | ev ratio median (geo) | top hit / chance | ctrl ratio median | ctrl hit / chance | last-5 ratio | top-group position |'); P('|---|---|---|---|---|---|---|---|---|')
for nm in NM:
    for li in sorted(R.layer.unique()):
        a = agg(R[(R.read == nm) & (R.layer == li)])
        P(f"| {NM[nm]} | {li} | {a['n']} | {a['med']:.2f} ({a['gmean']:.2f}) | {a['hx']:.2f} ({a['hit']:.3f} vs {a['ch']:.3f}) | {a['cmed']:.2f} | {a['chx']:.2f} | {a['last5']:.2f} | {a['toprel']:.2f} |")
    a = agg(R[R.read == nm]); P(f"| {NM[nm]} | all 6 | {a['n']} | {a['med']:.2f} ({a['gmean']:.2f}) | {a['hx']:.2f} | {a['cmed']:.2f} | {a['chx']:.2f} | {a['last5']:.2f} | {a['toprel']:.2f} |")
P('\n## 2. Best 5 heads per reading (by evidence ratio median; control in brackets)\n')
P('| reading | layer · head | ev ratio median (ctrl) | hit / chance (ctrl) |'); P('|---|---|---|---|')
for nm in NM:
    H = [(li, h, agg(g)) for (li, h), g in R[R.read == nm].groupby(['layer', 'head'])]
    for li, h, a in sorted(H, key=lambda t: -t[2]['med'])[:5]: P(f"| {NM[nm]} | {li} · {h} | {a['med']:.2f} ({a['cmed']:.2f}) | {a['hx']:.2f} ({a['chx']:.2f}) |")
P('\n## 3. Own read right vs wrong (all 6 layers and 8 heads pooled; ev ratio median / hit÷chance), difference of medians with 95% video bootstrap (2,000)\n')
P('| reading | right | wrong | ratio diff [95% CI] |'); P('|---|---|---|---|')
rng = np.random.RandomState(138); vv = np.array(vids)
for nm in NM:
    d = R[R.read == nm]; a1 = agg(d[d.right == 1]); a0 = agg(d[d.right == 0]); Gv = {v: g for v, g in d.groupby('video')}; bs = []
    for _ in range(2000):
        s = pd.concat([Gv[v] for v in rng.choice(vv, len(vv)) if v in Gv]); bs.append(s[s.right == 1].ratio.median() - s[s.right == 0].ratio.median())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    P(f"| {NM[nm]} | {a1['med']:.2f} / {a1['hx']:.2f} | {a0['med']:.2f} / {a0['hx']:.2f} | {a1['med'] - a0['med']:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
P('\n## 4. Attention by group position (mean ratio to uniform over 5 position bins; all layers and heads; answer position and question+option tokens)\n')
P('| reading | first 20% | 20–40% | 40–60% | 60–80% | last 20% |'); P('|---|---|---|---|---|---|')
for nm in ('last', 'qo', 'all'):
    bins = np.zeros(5); cnt = 0
    for v in vids:
        m = json.load(open(f'{D}/{v}.json')); PM = np.load(f'{D}/{v}.npz')['PM']; nG = m['nG']; r = m['reads'].index(nm)
        p = PM[:, r] / PM[:, r].sum(-1, keepdims=True); b = np.minimum((np.arange(nG) * 5) // nG, 4)
        for k in range(5): bins[k] += (p[..., b == k].sum(-1) / ((b == k).sum() / nG)).sum()
        cnt += p.shape[0] * p.shape[1] * p.shape[2]
    P(f"| {NM[nm]} | " + ' | '.join(f'{x / cnt:.2f}' for x in bins) + ' |')
P('\n## 5. Task (all layers/heads pooled; ev ratio median / hit÷chance)\n')
P('| task | n q | answer position | question tokens | option tokens | question+option |'); P('|---|---|---|---|---|---|')
for t in sorted(Q.task.unique()):
    cells = []
    for nm in ('last', 'q', 'o', 'qo'):
        a = agg(R[(R.read == nm) & (R.task == t)]); cells.append(f"{a['med']:.2f} / {a['hx']:.2f}")
    P(f"| {t} | {int((Q.task == t).sum())} | " + ' | '.join(cells) + ' |')
txt = '\n'.join(out); open(f'{OUT}/an138_out.md', 'w').write(txt); print(txt)
