"""ovo-137 analysis (CPU): evidence share / lift / top-30-s-window hit / retention of the r0 (detail store alone) question attention,
from results/r137/lvb/<video>.npz + .json (m137.py). Evidence seconds of a question: chunks c with c < ev_b and c + 1 > ev_a (m111b rule,
no pad; ev_a / ev_b are video seconds, chunk c = second [c, c+1)); empty -> {floor(ev_a)}. Evidence windows: 30-s tiles of the cache
(results/r101 tiles, m130b.evg rule: tile [a, b) with a <= ev_b and b > ev_a; none -> nearest tile centre). Control: a random span of the
same number of seconds, same video, not overlapping the evidence seconds, RandomState(137000 + question id).
Per (question, store layer, query head; KV head = query head // 4): share = store-visual mass in span / store-visual mass; frac = kept
visual entries of that KV head in span / kept visual entries; lift = share / frac (only frac > 0); top window = tile with the largest
store-visual mass among tiles with >= 1 kept entry; chance = span tiles with kept entries / tiles with kept entries.
Writes results/r137/an137_out.md and results/r137/per_question.csv."""
import os, json, glob, sys, numpy as np, collections
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = os.environ.get('AN_D', f'{B}/results/r137/lvb'); OUT = os.environ.get('AN_OUT', f'{B}/results/r137')
W = int(os.environ.get('AN_W', '0'))   # 0 = answer position (last suffix token), 1 = mean over all suffix queries
vids = sorted(os.path.basename(f)[:-5] for f in glob.glob(f'{D}/*.json'))
def ev_secs(a, b, nC):
    s = [c for c in range(nC) if c < b and c + 1 > a]
    return np.array(s if s else [min(int(np.floor(a)), nC - 1)])
def tiles_hit(sp, a, b):
    h = np.where((sp[:, 0] <= b) & (sp[:, 1] > a))[0]
    return h if len(h) else np.array([int(np.argmin(np.abs(sp.mean(1) - (a + b) / 2)))])
R = []   # one row per (question, store layer, query head, span kind)
Q = []   # one row per question
CATR = []
for v in vids:
    m = json.load(open(f'{D}/{v}.json')); z = np.load(f'{D}/{v}.npz'); MS, MR, CAT, CNT, VS, RC = z['MS'], z['MR'], z['CAT'], z['CNT'], z['VIS_SEC'], z['RCNT']
    nC = m['nC']; sp = np.array(m['tiles'], float); HQ = m['HQ']; NKV = m['NKV']; rep = HQ // NKV; SLs = m['store_layers']; r_lo = m['r_lo']
    tile_of = np.zeros(nC, int)
    for t, (a, b) in enumerate(m['tiles']): tile_of[a:b] = t
    nT = len(sp)
    for qi, i in enumerate(m['qs']):
        x = m['q'][str(i)]; right = int(np.argmax(x['lg']) == x['gt']); ea, eb = float(x['ev_a']), float(x['ev_b'])
        es = ev_secs(ea, eb, nC); L = len(es); rs = np.random.RandomState(137000 + int(i)); evset = set(es.tolist())
        ok = [s for s in range(0, nC - L + 1) if not (set(range(s, s + L)) & evset)]
        cs = None
        if ok: s0 = ok[rs.randint(len(ok))]; cs = np.arange(s0, s0 + L)
        spans = {'ev': (es, tiles_hit(sp, ea, eb))}
        if cs is not None: spans['ctrl'] = (cs, tiles_hit(sp, float(cs[0]), float(cs[-1] + 1) - 1e-6))
        # retention per store layer: kept visual entries in the evidence seconds / stream visual tokens there (mean over KV heads)
        ret = {SLs[a_]: float(CNT[a_][:, es].sum() / (NKV * max(1, VS[es].sum()))) for a_ in range(len(SLs))}; ret_all = {SLs[a_]: float(CNT[a_].sum() / (NKV * VS.sum())) for a_ in range(len(SLs))}
        none_left = {SLs[a_]: int(CNT[a_][:, es].sum() == 0) for a_ in range(len(SLs))}
        er = es[es >= r_lo] - r_lo; in_rec = int(RC[er].sum() > 0) if len(er) else 0
        Q.append(dict(video=v, id=i, task=x['task'], right=right, ev_a=ea, ev_b=eb, ev_sec=L, ev_groups=len(x['ev_groups']), long=int(len(x['ev_groups']) >= 20), ev_in_recent=in_rec,
                      **{f'ret_L{li}': round(ret[li], 4) for li in SLs}, **{f'retall_L{li}': round(ret_all[li], 4) for li in SLs}, **{f'none_L{li}': none_left[li] for li in SLs}))
        for a_, li in enumerate(SLs):
            for hq in range(HQ):
                h = hq // rep; cnt = CNT[a_, h]; ms = MS[qi, W, a_, hq]; tot_m = ms.sum(); tot_c = cnt.sum()
                wm = np.bincount(tile_of, weights=ms, minlength=nT); wc = np.bincount(tile_of, weights=cnt, minlength=nT); kept = wc > 0
                top = int(np.argmax(np.where(kept, wm, -1)))
                for kind, (ss, th) in spans.items():
                    frac = cnt[ss].sum() / tot_c if tot_c else np.nan; share = ms[ss].sum() / tot_m if tot_m > 0 else np.nan
                    thk = [t for t in th if kept[t]]; chance = len(thk) / kept.sum() if kept.sum() else np.nan
                    R.append(dict(video=v, id=i, layer=li, head=hq, kind=kind, right=right, long=int(len(x['ev_groups']) >= 20), task=x['task'], share=share, frac=frac,
                                  lift=(share / frac if frac > 0 else np.nan), hit=(int(top in thk) if thk else 0), chance=(chance if thk else 0.0), has=int(frac > 0), mass=tot_m))
        for j, li in enumerate(m['layers']):
            for hq in range(HQ): CATR.append(dict(layer=li, head=hq, right=right, **{c_: float(CAT[qi, W, j, hq, k]) for k, c_ in enumerate(m['cats'])}))
import pandas as pd
R = pd.DataFrame(R); Q = pd.DataFrame(Q); CATR = pd.DataFrame(CATR)
Q.to_csv(f'{OUT}/per_question.csv', index=False)
SLs = sorted(R.layer.unique())
def agg(df):
    d = df[df.has == 1]
    hit = d.hit.mean() if len(d) else np.nan; ch = d.chance.mean() if len(d) else np.nan
    return dict(n=len(d), share=d.share.mean(), frac=d.frac.mean(), lift_med=d.lift.median(), lift_mean_log=float(np.exp(np.log(d.lift.clip(lower=1e-6)).mean())) if len(d) else np.nan,
                lift_pool=(d.share.mean() / d.frac.mean() if len(d) else np.nan), lift_gt1=(d.lift > 1).mean(), hit=hit, chance=ch, hit_x=(hit / ch if ch else np.nan))
def fmt(x, p=2): return '—' if x is None or (isinstance(x, float) and np.isnan(x)) else (f'{x:.{p}f}' if isinstance(x, (float, np.floating)) else str(x))
out = []; P = lambda s='': out.append(s)
P(f'# ovo-137 an137 output (W={W}: {"answer position = last suffix token" if W == 0 else "mean over all suffix queries"})'); P()
P(f'videos {len(vids)}, questions {len(Q)}, right (r0, original order) {int(Q.right.sum())}'); P()
P('## 1. Per layer (all 8 query heads pooled; question x head pairs with >= 1 kept entry in the span)'); P()
P('| layer | span | n pairs | evidence share | kept fraction in span | mean share / mean fraction | median lift | geo-mean lift | lift > 1 | top-window hit | chance | hit / chance |'); P('|---|---|---|---|---|---|---|---|---|---|---|---|')
for li in SLs:
    HC = set(zip(R[R.kind == 'ctrl'].video, R[R.kind == 'ctrl'].id))
    for kind in ('ev', 'evm', 'ctrl'):
        d_ = R[(R.layer == li) & (R.kind == ('ctrl' if kind == 'ctrl' else 'ev'))]
        if kind == 'evm': d_ = d_[[k in HC for k in zip(d_.video, d_.id)]]
        a = agg(d_)
        P(f"| {li} | {dict(ev='evidence (all)', evm='evidence (questions with a control)', ctrl='random control')[kind]} | {a['n']} | {fmt(a['share'], 3)} | {fmt(a['frac'], 3)} | {fmt(a['lift_pool'])} | {fmt(a['lift_med'])} | {fmt(a['lift_mean_log'])} | {fmt(a['lift_gt1'])} | {fmt(a['hit'], 3)} | {fmt(a['chance'], 3)} | {fmt(a['hit_x'])} |")
P(); P('Evidence minus control (median lift; mean share / mean fraction; pooled heads), 95% bootstrap over videos (2,000):'); P()
P('| layer | median lift ev − ctrl [95% CI] | mean share/mean frac ev − ctrl [95% CI] |'); P('|---|---|---|')
_rng = np.random.RandomState(1370); _vv = np.array(vids)
for li in SLs:
    d = R[(R.layer == li) & (R.has == 1)]; G_ = {v: g for v, g in d.groupby('video')}
    def _st(x):
        e, c = x[x.kind == 'ev'], x[x.kind == 'ctrl']
        return e.lift.median() - c.lift.median(), e.share.mean() / e.frac.mean() - c.share.mean() / c.frac.mean()
    o = _st(d); bs = np.array([_st(pd.concat([G_[v] for v in _rng.choice(_vv, len(_vv)) if v in G_])) for _ in range(2000)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    P(f"| {li} | {o[0]:+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}] | {o[1]:+.2f} [{lo[1]:+.2f}, {hi[1]:+.2f}] |")
P(); P('## 2. Per head (evidence; control in brackets), sorted by median lift'); P()
P('| layer | head | n | median lift (ctrl) | hit / chance (ctrl) | hit | chance | share |'); P('|---|---|---|---|---|---|---|---|')
HT = []
for li in SLs:
    for hq in sorted(R['head'].unique()):
        a = agg(R[(R.layer == li) & (R['head'] == hq) & (R.kind == 'ev')]); c = agg(R[(R.layer == li) & (R['head'] == hq) & (R.kind == 'ctrl')]); HT.append((li, hq, a, c))
for li, hq, a, c in sorted(HT, key=lambda t: -t[2]['lift_med']):
    P(f"| {li} | {hq} | {a['n']} | {fmt(a['lift_med'])} ({fmt(c['lift_med'])}) | {fmt(a['hit_x'])} ({fmt(c['hit_x'])}) | {fmt(a['hit'], 3)} | {fmt(a['chance'], 3)} | {fmt(a['share'], 3)} |")
best = [t for t in sorted(HT, key=lambda t: -t[2]['lift_med'])][:3]
P(); P('## 3. Split by answer, evidence length, task (median lift / hit÷chance; layers pooled per layer; best 3 heads pooled)'); P()
P('| subset | n q | ' + ' | '.join(f'L{li} lift / hit×' for li in SLs) + ' | best-3-heads lift / hit× | best-3 ctrl lift |'); P('|' + '---|' * (len(SLs) + 4))
def subset_row(name, mask_q):
    ids = set(zip(Q[mask_q].video, Q[mask_q].id)); sel = R[[k in ids for k in zip(R.video, R.id)]]
    cells = []
    for li in SLs: a = agg(sel[(sel.layer == li) & (sel.kind == 'ev')]); cells.append(f"{fmt(a['lift_med'])} / {fmt(a['hit_x'])}")
    bm = np.zeros(len(sel), bool)
    for li, hq, _, _ in best: bm |= ((sel.layer == li) & (sel['head'] == hq)).values
    a = agg(sel[bm & (sel.kind == 'ev').values]); c = agg(sel[bm & (sel.kind == 'ctrl').values])
    P(f"| {name} | {int(mask_q.sum())} | " + ' | '.join(cells) + f" | {fmt(a['lift_med'])} / {fmt(a['hit_x'])} | {fmt(c['lift_med'])} |")
subset_row('all', Q.right >= 0); subset_row('detail store right', Q.right == 1); subset_row('detail store wrong', Q.right == 0)
subset_row('evidence >= 20 groups', Q.long == 1); subset_row('evidence < 20 groups', Q.long == 0)
for t in sorted(Q.task.unique()): subset_row(f'task: {t}', Q.task == t)
# right minus wrong, cluster bootstrap by video, per store layer (median lift, pooled heads)
P(); P('## 4. Right minus wrong: difference of median lift (pooled heads), 95% bootstrap over videos (2,000)'); P()
P('| layer | right median lift | wrong median lift | difference [95% CI] |'); P('|---|---|---|---|')
rng = np.random.RandomState(137); vv = np.array(vids)
for li in SLs:
    d = R[(R.layer == li) & (R.kind == 'ev') & (R.has == 1)]
    obs = d[d.right == 1].lift.median() - d[d.right == 0].lift.median(); bs = []
    G = {v: g for v, g in d.groupby('video')}
    for _ in range(2000):
        s = pd.concat([G[v] for v in rng.choice(vv, len(vv)) if v in G]); bs.append(s[s.right == 1].lift.median() - s[s.right == 0].lift.median())
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    P(f"| {li} | {fmt(d[d.right == 1].lift.median())} | {fmt(d[d.right == 0].lift.median())} | {obs:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
P(); P('## 5. Retention of evidence entries at question time (B1 eviction)'); P()
P('| store layer | mean kept fraction of the evidence seconds\' visual tokens (mean over KV heads) | median | kept fraction of all visual tokens of the video (mean over questions) | evidence / overall | questions with no evidence entry left (both KV heads) |'); P('|---|---|---|---|---|---|')
for li in SLs: P(f"| {li} | {Q[f'ret_L{li}'].mean():.4f} | {Q[f'ret_L{li}'].median():.4f} | {Q[f'retall_L{li}'].mean():.4f} | {Q[f'ret_L{li}'].mean() / Q[f'retall_L{li}'].mean():.2f} | {int(Q[f'none_L{li}'].sum())} / {len(Q)} |")
P(f'\nquestions whose evidence seconds overlap the recent window: {int(Q.ev_in_recent.sum())} / {len(Q)}; evidence seconds per question: median {Q.ev_sec.median():.0f}, mean {Q.ev_sec.mean():.0f}')
P(); P('## 6. Where the attention goes (mean over questions and query heads), all 6 full-attention layers'); P()
P('| layer | prefix | store visual | store other (timestamps/markers) | recent visual | recent other | question suffix |'); P('|---|---|---|---|---|---|---|')
for li in sorted(CATR.layer.unique()):
    d = CATR[CATR.layer == li]; P(f"| {li} | " + ' | '.join(f'{d[c_].mean():.3f}' for c_ in ('prefix', 'store_vis', 'store_other', 'rec_vis', 'rec_other', 'suffix')) + ' |')
# pre-stated reading
yes_heads = [(li, hq) for li, hq, a, c in HT if a['lift_med'] >= 3 and a['hit_x'] >= 3]
lay_stats = {li: agg(R[(R.layer == li) & (R.kind == 'ev')]) for li in SLs}
no_ = all(lay_stats[li]['lift_med'] <= 1.5 and lay_stats[li]['hit_x'] <= 1.5 for li in SLs)
P(); P('## 7. Pre-stated reading'); P()
P(f'heads with median lift >= 3 and hit >= 3x chance: {yes_heads if yes_heads else "none"}')
P('layer-pooled: ' + ', '.join(f"L{li} lift {lay_stats[li]['lift_med']:.2f}, hit {lay_stats[li]['hit_x']:.2f}x" for li in SLs))
P('label: ' + ('YES (finds evidence frames)' if yes_heads else ('NO (generic content)' if no_ else 'CLUE')))
txt = '\n'.join(out); open(f'{OUT}/an137_out{"" if W == 0 else "_mean"}.md', 'w').write(txt); print(txt)
