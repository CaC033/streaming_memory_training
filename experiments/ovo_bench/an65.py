"""ovo-65 analysis (local). usage: python an65.py <dir with v/*.jsonl> <an56_perq.csv> <ovo54 matrix csv> <r56 jsonl dir> <outprefix>"""
import sys, json, glob, os, numpy as np, pandas as pd
D, P56, MX, R56, OUT = sys.argv[1:6]
rows, vrows = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vrows).append(r)
RD = [k for k in ['F', 'S1', 'S2', 'S3', 'S4', 'S3inf'] if k in rows[0]['R']]
def corr(lg, gt): return int(int(np.argmax(lg)) == gt)
def marg(lg, gt): lg = np.array(lg); return float(lg[gt] - np.max(np.delete(lg, gt)))
rec = []
for r in rows:
    d = dict(id=r['id'], video=r['video'], task=r['task'], gt=r['gt'])
    for k in RD:
        lg = r['R'][k]['lg']; d[f'c_{k}'] = corr(lg, r['gt']); d[f'm_{k}'] = marg(lg, r['gt']); d[f'p_{k}'] = int(np.argmax(lg))
        if k != 'F':
            ds = r['dist'][k]; d[f'dfin_{k}'] = ds['fin']
            for j, x in enumerate(ds['attn']): d[f'dattn{j}_{k}'] = x
            for j, x in enumerate(ds['block']): d[f'dblk{j}_{k}'] = x
            cv = r['cov'].get(k)
            if cv: d[f'evany_{k}'] = cv['ev_tok_any']; d[f'evcell_{k}'] = cv['ev_frac_per_cell']; d[f'evcells_{k}'] = cv['cells_with_ev']; d[f'evchk_{k}'] = cv['ev_chunks_any']
        sh = r['R'][k]['sh']   # {layer: [ev(16), old(16), rec(16)]}
        L = sorted(sh, key=int)
        d[f'shev_{k}'] = float(np.mean([np.mean(sh[l][0]) for l in L])); d[f'shold_{k}'] = float(np.mean([np.mean(sh[l][1]) for l in L]))
        for l in L: d[f'shev_L{l}_{k}'] = float(np.mean(sh[l][0]))
    rec.append(d)
T = pd.DataFrame(rec).sort_values('id').reset_index(drop=True)
M = pd.read_csv(MX).set_index('id')
T['strict'] = T['id'].map(M['n54_in_strict']).fillna(0).astype(bool)
T['reverse'] = T['id'].map(M['n54_in_reverse']).fillna(0).astype(bool)
T['bothright'] = T['id'].map(M['n54_in_right']).fillna(0).astype(bool)
T['run_lost'] = (T.c_F == 1) & (T.c_S1 == 0); T['run_rev'] = (T.c_F == 0) & (T.c_S1 == 1); T['run_both'] = (T.c_F == 1) & (T.c_S1 == 1)
P = pd.read_csv(P56).set_index('id')
for k in ['A_stream', 'A_mask', 'head_self', 'topsum', 'head_rand', 'F']:
    T[f'c56_{k}'] = T['id'].map(P[f'c_{k}'])
    T[f'm56_{k}'] = T['id'].map(P[f'm_{k}'])
# ovo-56 A_stream predictions for agreement
p56 = {}
for f in glob.glob(f'{R56}/p*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'q': p56[r['id']] = {k: int(np.argmax(r['R'][k]['lg'])) for k in ('A_stream', 'F', 'head_self', 'A_mask')} | {'lgA': r['R']['A_stream']['lg']}
GR = [('all', np.ones(len(T), bool)), ('strict', T.strict.values), ('reverse', T.reverse.values), ('bothright', T.bothright.values),
      ('run_lost', T.run_lost.values), ('run_rev', T.run_rev.values), ('run_both', T.run_both.values)]
vid = T.video.values; uv = np.unique(vid); rng = np.random.default_rng(0); NB = 2000
BI = [rng.integers(0, len(uv), len(uv)) for _ in range(NB)]
vix = {v: np.where(vid == v)[0] for v in uv}
def boot(x, mask, pp=False):
    """sum (count) or mean*100 (pp) of x over mask, video-cluster bootstrap."""
    x = np.asarray(x, float); m = np.asarray(mask, bool)
    pt = x[m].sum() if not pp else 100 * x[m].mean()
    bs = []
    for b in BI:
        ii = np.concatenate([vix[uv[j]] for j in b]); mm = m[ii]
        if mm.sum() == 0: continue
        bs.append(x[ii][mm].sum() if not pp else 100 * x[ii][mm].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return pt, lo, hi
def fmt(t, d=1): return f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]'
out = []; P_ = lambda *a: out.append(' '.join(str(x) for x in a))
P_('# ovo-65 analysis'); P_('questions', len(T), 'videos', len(uv), 'readings', RD)
P_('groups', {g: int(m.sum()) for g, m in GR})
# validity
ag = [p56[i]['A_stream'] == p for i, p in zip(T.id, T.p_S1) if i in p56]; P_('S1 vs ovo-56 A_stream answer agreement', round(np.mean(ag), 4), 'n', len(ag))
dl = [np.max(np.abs(np.array(p56[i]['lgA']) - np.array(r['R']['S1']['lg']))) for i, r in zip(T.id, sorted(rows, key=lambda r: r['id'])) if i in p56]
P_('S1 vs ovo-56 A_stream max|dlogit| median', round(float(np.median(dl)), 4), 'max', round(float(np.max(dl)), 4), 'exact-zero share', round(float(np.mean(np.array(dl) == 0)), 3))
agF = [p56[i]['F'] == p for i, p in zip(T.id, T.p_F) if i in p56]; P_('F vs ovo-56 F answer agreement', round(np.mean(agF), 4))
for v in vrows:
    P_('video', v['video'], 'nC', v['nC'], 'nA_end', v['nA_end'], 'cells', {k: (x['n_entries_end'], x['deficit'], x['recent_mismatch']) for k, x in v['cell_stream'].items()}, 'sec', v['sec_total'])
# accuracy table
P_('\n## accuracy (correct count; paired diff vs S1 count [95% video bootstrap])')
P_('| reading | ' + ' | '.join(f'{g} ({int(m.sum())})' for g, m in GR) + ' |')
for k in RD:
    cells = []
    for g, m in GR:
        n = int(T[f'c_{k}'][m].sum())
        cells.append(f'{n}' if k == 'S1' else f'{n} ({fmt(boot(T[f"c_{k}"] - T.c_S1, m), 1)})')
    P_(f'| {k} | ' + ' | '.join(cells) + ' |')
P_('\n## paired comparisons on all 314 (pp) and margin')
CMP = [('S3', 'S1'), ('S3', 'S4'), ('S3', 'S2'), ('S2', 'S1'), ('S4', 'S1'), ('F', 'S1'), ('F', 'S3')]
CMP = [c for c in CMP if c[0] in RD and c[1] in RD]
SUM = {}
for a, b in CMP:
    for g, m in GR:
        t = boot(T[f'c_{a}'] - T[f'c_{b}'], m, pp=True); tm = boot(T[f'm_{a}'] - T[f'm_{b}'], m, pp=False)
        tm = (tm[0] / max(1, m.sum()), tm[1] / max(1, m.sum()), tm[2] / max(1, m.sum()))
        tc = boot(T[f'c_{a}'] - T[f'c_{b}'], m)
        SUM[f'{a}-{b}|{g}'] = dict(pp=t, count=tc, margin=tm)
        P_(f'{a}-{b} {g}: pp {fmt(t)}; count {fmt(tc)}; margin/q {fmt(tm, 2)}')
# four-cell
P_('\n## four-cell S3 vs S1 per group (both, only S3, only S1, neither)')
for g, m in GR:
    a, b = T.c_S3[m], T.c_S1[m]; P_(g, int(((a == 1) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum()))
P_('answer change rate S3 vs S1', round(float((T.p_S3 != T.p_S1).mean()), 4), '; S4 vs S1', round(float((T.p_S4 != T.p_S1).mean()), 4), '; S2 vs S1', round(float((T.p_S2 != T.p_S1).mean()), 4),
   '; S1 vs ovo-56 A_stream (cross job)', round(1 - float(np.mean(ag)), 4))
# masked vs stream
P_('\n## ovo-56 masked vs streamed (same questions)')
for a, b, am, bm in [('S3', 'S1', 'head_self', 'A_mask'), ('S2', 'S1', 'topsum', 'A_mask'), ('S4', 'S1', 'head_rand', 'A_mask'), ('S3', 'S4', 'head_self', 'head_rand'), ('S3', 'S2', 'head_self', 'topsum')]:
    for g, m in GR[:4]:
        ts = boot(T[f'c_{a}'] - T[f'c_{b}'], m, pp=True); tm = boot(T[f'c56_{am}'] - T[f'c56_{bm}'], m, pp=True)
        P_(f'{g}: stream {a}-{b} {fmt(ts)} | masked {am}-{bm} {fmt(tm)} | ratio {ts[0] / tm[0] if tm[0] else float("nan"):.2f}')
for a, am in [('S3', 'head_self'), ('S2', 'topsum'), ('S4', 'head_rand'), ('S1', 'A_mask'), ('S1', 'A_stream')]:
    P_(f'correct-set agreement {a} vs masked {am}:', round(float((T[f"c_{a}"] == T[f"c56_{am}"]).mean()), 4), 'acc stream', round(T[f"c_{a}"].mean() * 100, 1), 'masked', round(T[f"c56_{am}"].mean() * 100, 1))
# drift
P_('\n## cosine distance to F at last question token (mean over q)')
for g, m in GR[:4]:
    for k in [x for x in RD if x != 'F']:
        P_(g, k, 'attn L3..31', [round(float(T[f'dattn{j}_{k}'][m].mean()), 4) for j in range(8)], 'final', round(float(T[f'dfin_{k}'][m].mean()), 4),
           'block 7/15/23/31', [round(float(T[f'dblk{j}_{k}'][m].mean()), 4) for j in (7, 15, 23, 31)])
for a, b in [('S3', 'S1'), ('S3', 'S4'), ('S3', 'S2')]:
    t = boot(T[f'dfin_{a}'] - T[f'dfin_{b}'], np.ones(len(T), bool)); P_(f'final-hidden distance {a}-{b} mean', fmt((t[0] / len(T), t[1] / len(T), t[2] / len(T)), 4))
    for j in range(8):
        t = boot(T[f'dattn{j}_{a}'] - T[f'dattn{j}_{b}'], np.ones(len(T), bool)); P_(f'  attn layer idx {j} {a}-{b}', fmt((t[0] / len(T), t[1] / len(T), t[2] / len(T)), 4))
# coverage
P_('\n## retention structure (video mean)')
for k in [x for x in RD if x not in ('F',)]:
    st = [v['stats'][k] for v in vrows if k in v['stats']]
    if st: P_(k, {f: round(float(np.mean([s[f] for s in st])), 4) for f in st[0] if isinstance(st[0][f], (int, float))})
P_('\n## evidence coverage (mean over q with evidence in old part)')
for k in [x for x in RD if x != 'F']:
    if f'evany_{k}' in T:
        for g, m in GR[:4]:
            mm = m & T[f'evany_{k}'].notna().values
            P_(k, g, 'n', int(mm.sum()), 'ev tok in >=1 cell', round(float(T[f'evany_{k}'][mm].mean()), 4), 'per cell', round(float(T[f'evcell_{k}'][mm].mean()), 4),
               'cells with ev', round(float(T[f'evcells_{k}'][mm].mean()), 2), 'ev chunks any', round(float(T[f'evchk_{k}'][mm].mean()), 4), 'no ev at all', int((T[f'evany_{k}'][mm] == 0).sum()))
P_('\n## attention share of last query (mean over 8 layers x 16 heads)')
for g, m in GR[:4]:
    P_(g, {k: (round(float(T[f'shev_{k}'][m].mean()), 4), round(float(T[f'shold_{k}'][m].mean()), 4)) for k in RD})
L = sorted({int(c.split('_L')[1].split('_')[0]) for c in T.columns if c.startswith('shev_L')})
for k in RD: P_('evidence share by layer', k, 'strict', [round(float(T[f'shev_L{l}_{k}'][T.strict].mean()), 4) for l in L])
open(OUT + '_out.txt', 'w').write('\n'.join(out) + '\n'); T.to_csv(OUT + '_perq.csv', index=False)
json.dump({k: {kk: [round(float(x), 4) for x in vv] for kk, vv in v.items()} for k, v in SUM.items()}, open(OUT + '_summary.json', 'w'), indent=1)
print('\n'.join(out))
