"""ovo-66 summary (run on Spartan with the videoGen python): python an66.py results/r66 results/r66/groups54.csv"""
import sys, json, glob, numpy as np, pandas as pd
D, G = sys.argv[1:3]
rows, vrows = [], []
for f in sorted(glob.glob(f'{D}/v/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vrows).append(r)
def ref(cond):
    out = {}
    for d in ('lvb_main', 'lvb_topup'):
        for f in sorted(glob.glob(f'results/{d}/{cond}_use_b0_M8192_p*.jsonl')):
            for l in open(f):
                r = json.loads(l)
                if r.get('kind') == 'q' and r['reading'] == 'main': out[r['id']] = (r['pred'], int(r['correct']))   # later rows override (topup)
    return out
RA, RF = ref('store'), ref('full')
rec = []
for r in rows:
    d = dict(id=r['id'], video=r['video'], task=r['task'], gt=r['gt'], nC=r['nC'])
    for k in ('S1', 'S3'):
        lg = np.array(r['R'][k]['lg']); d[f'p_{k}'] = int(lg.argmax()); d[f'c_{k}'] = int(d[f'p_{k}'] == r['gt'])
        d[f'm_{k}'] = float(lg[r['gt']] - np.delete(lg, r['gt']).max())
        cv = (r['cov'] or {}).get(k); d[f'evany_{k}'] = cv['ev_tok_any'] if cv else np.nan
        sh = r['R'][k]['sh']; d[f'shev_{k}'] = float(np.mean([np.mean(sh[l][0]) for l in sh]))
    if r.get('dist'): d['dfin_S3_S1'] = r['dist']['S3_vs_S1']['fin']; d.update({f'dattn{j}': x for j, x in enumerate(r['dist']['S3_vs_S1']['attn'])})
    d['p_refA'], d['c_refA'] = RA.get(r['id'], (np.nan, np.nan)); d['p_refF'], d['c_refF'] = RF.get(r['id'], (np.nan, np.nan))
    rec.append(d)
T = pd.DataFrame(rec).sort_values('id').reset_index(drop=True)
T['grp'] = T['id'].map(pd.read_csv(G).set_index('id')['n54_group'])
uv = np.unique(T.video); vix = {v: np.where(T.video.values == v)[0] for v in uv}; rng = np.random.default_rng(0)
BI = [rng.integers(0, len(uv), len(uv)) for _ in range(2000)]
def boot(x, m, pp):
    x = np.asarray(x, float); m = np.asarray(m, bool); f = (lambda a: 100 * a.mean()) if pp else (lambda a: a.sum())
    bs = []
    for b in BI:
        ii = np.concatenate([vix[uv[j]] for j in b]); mm = m[ii]
        if mm.any(): bs.append(f(x[ii][mm]))
    if not m.any() or not bs: return (float('nan'),) * 3
    lo, hi = np.percentile(bs, [2.5, 97.5]); return f(x[m]), lo, hi
F = lambda t, d=1: f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]'
o = []; P = lambda *a: o.append(' '.join(str(x) for x in a))
P('questions', len(T), 'videos', len(uv), 'drift videos', int(sum(v['drift'] for v in vrows)))
P('cells check (all videos entries==S1, deficit 0, recent mismatch 0):', all(v['cell_stream']['S3']['n_entries_end'] == v['nA_end'] and v['cell_stream']['S3']['deficit'] == 0 and v['cell_stream']['S3']['recent_mismatch'] == 0 for v in vrows))
P('S1 vs existing store A (lvb_main/topup main) answer agreement', round(float((T.p_S1 == T.p_refA).mean()), 4), '; correct-flag agreement', round(float((T.c_S1 == T.c_refA).mean()), 4))
P('accuracy %: S1', round(100 * T.c_S1.mean(), 2), 'S3', round(100 * T.c_S3.mean(), 2), 'existing A', round(100 * T.c_refA.mean(), 2), 'existing full KV', round(100 * T.c_refF.mean(), 2))
al = np.ones(len(T), bool)
P('MAIN S3-S1 all 1549 (pp):', F(boot(T.c_S3 - T.c_S1, al, True)), '; count', F(boot(T.c_S3 - T.c_S1, al, False)), '; margin/q', F(tuple(x / len(T) for x in boot(T.m_S3 - T.m_S1, al, False)), 3))
P('four-cell S3 vs S1 (both, only S3, only S1, neither):', int(((T.c_S3 == 1) & (T.c_S1 == 1)).sum()), int(((T.c_S3 == 1) & (T.c_S1 == 0)).sum()), int(((T.c_S3 == 0) & (T.c_S1 == 1)).sum()), int(((T.c_S3 == 0) & (T.c_S1 == 0)).sum()))
P('\n| group (ovo-54) | n | S1 | S3 | S3-S1 count [95%] | S3-S1 pp [95%] |'); P('|---|---|---|---|---|---|')
for g in ['right', 'strict_lost', 'reverse', 'other', 'wide_only']:
    m = (T.grp == g).values
    P(f'| {g} | {int(m.sum())} | {int(T.c_S1[m].sum())} | {int(T.c_S3[m].sum())} | {F(boot(T.c_S3 - T.c_S1, m, False))} | {F(boot(T.c_S3 - T.c_S1, m, True))} |')
P('\n| task | n | S1 % | S3 % | S3-S1 pp [95%] |'); P('|---|---|---|---|---|')
for t in sorted(T.task.unique()):
    m = (T.task == t).values; P(f'| {t} | {int(m.sum())} | {100 * T.c_S1[m].mean():.1f} | {100 * T.c_S3[m].mean():.1f} | {F(boot(T.c_S3 - T.c_S1, m, True))} |')
lm = (T.nC > 4400).values
for nm, m in (('videos <=4400 s', ~lm), ('videos >4400 s', lm)): P(nm, 'n', int(m.sum()), 'S3-S1 pp', F(boot(T.c_S3 - T.c_S1, m, True)))
P('\nevidence token in >=1 cell (mean over q): S1', round(float(T.evany_S1.mean()), 4), 'S3', round(float(T.evany_S3.mean()), 4), '; evidence attention share S1', round(float(T.shev_S1.mean()), 4), 'S3', round(float(T.shev_S3.mean()), 4))
st = lambda k, f: round(float(np.mean([v['stats'][k][f] for v in vrows])), 4)
P('old tokens in >=1 cell (video mean): S1', st('S1', 'cover'), 'S3', st('S3', 'cover'), '; S3 cells per kept token', st('S3', 'k_mean'), '; S3 text share kept', st('S3', 'text_frac_kept'))
if 'dfin_S3_S1' in T:
    m = T.dfin_S3_S1.notna(); P('drift (S3 vs S1, %d q): final hidden cos dist' % int(m.sum()), round(float(T.dfin_S3_S1[m].mean()), 4), 'attn layers 3..31', [round(float(T[f'dattn{j}'][m].mean()), 4) for j in range(8)])
P('GPU stream seconds total S1', round(sum(v['sec']['S1_stream'] for v in vrows)), 'S3', round(sum(v['sec']['S3_stream'] for v in vrows)), 'video total', round(sum(v['sec_total'] for v in vrows)))
open(f'{D}/an66_out.txt', 'w').write('\n'.join(o) + '\n'); T.to_csv(f'{D}/an66_perq.csv', index=False); print('\n'.join(o))
