"""ovo-56 / ovo-57 analysis (CPU). Inputs: results/r56/p*.jsonl, ovo-51 per-question table (groups), ovo-54 root-cause matrix (strict / reverse),
r51 logits (cross-job reproduction). Prints everything the two reports use; writes an56_perq.csv and an56_summary.json."""
import json, glob, sys, numpy as np, pandas as pd
RES, P51, MX, R51, OUTD = sys.argv[1:6]
rows = [json.loads(l) for f in sorted(glob.glob(f'{RES}/p*.jsonl')) for l in open(f)]
Q = {r['id']: r for r in rows if r['kind'] == 'q'}; VID = {r['video']: r for r in rows if r['kind'] == 'video'}
p51 = pd.read_csv(P51); mx = pd.read_csv(MX).set_index('id'); r51 = {r['id']: r for r in map(json.loads, open(R51))}
L47 = p51[p51['role'] == 'lost']['id'].tolist(); C47 = p51[p51['role'] == 'control']['id'].tolist()
ids = sorted(Q); vids = sorted(VID)
G = {'lost47': L47, 'lost47_strict': [i for i in L47 if mx.loc[i, 'n54_in_strict'] == 1], 'strict_all': [i for i in ids if mx.loc[i, 'n54_in_strict'] == 1],
     'control47': C47, 'reverse': [i for i in ids if mx.loc[i, 'n54_in_reverse'] == 1], 'right': [i for i in ids if mx.loc[i, 'n54_in_right'] == 1], 'all': ids}
G = {k: [i for i in v if i in Q] for k, v in G.items()}
RD = sorted(set(k for i in ids for k in Q[i]['R']))
def mg(lg, gt): l = np.array(lg); o = np.delete(l, gt); return float(l[gt] - o.max())
def ok(lg, gt): return float(int(np.argmax(lg)) == gt)
M = {nm: {i: mg(Q[i]['R'][nm]['lg'], Q[i]['gt']) for i in ids if nm in Q[i]['R']} for nm in RD}
C = {nm: {i: ok(Q[i]['R'][nm]['lg'], Q[i]['gt']) for i in ids if nm in Q[i]['R']} for nm in RD}
S3 = 3
for base in ('ps05_w', 'ps05_nw', 'ps05_shuf', 'ps0_w', 'ps0_nw'):   # seed means
    M[base] = {i: np.mean([M[f'{base}_s{s}'][i] for s in range(S3)]) for i in ids}; C[base] = {i: np.mean([C[f'{base}_s{s}'][i] for s in range(S3)]) for i in ids}
M['head_shuf'] = {i: (M['head_shuf1'][i] + M['head_shuf2'][i]) / 2 for i in ids}; C['head_shuf'] = {i: (C['head_shuf1'][i] + C['head_shuf2'][i]) / 2 for i in ids}
vof = {i: Q[i]['video'] for i in ids}
rng = np.random.default_rng(0)
def boot(qs, f, B=2000):
    """f(list of ids) -> scalar; cluster bootstrap over videos."""
    vs = sorted(set(vof[i] for i in qs)); byv = {v: [i for i in qs if vof[i] == v] for v in vs}; est = f(qs); out = []
    for _ in range(B):
        pick = rng.choice(len(vs), len(vs)); s = [i for j in pick for i in byv[vs[j]]]; out.append(f(s))
    lo, hi = np.percentile(out, [2.5, 97.5]); return est, lo, hi
def fmt(t, d=2): return f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]'
def acc(nm, qs): return boot(qs, lambda s: np.mean([C[nm][i] for i in s]))
def dcorr(a, b, qs): return boot(qs, lambda s: np.sum([C[a][i] - C[b][i] for i in s]) * len(qs) / max(1, len(s)))
def dmarg(a, b, qs): return boot(qs, lambda s: np.mean([M[a][i] - M[b][i] for i in s]))
def recov(a, ref, qs): return boot(qs, lambda s: np.mean([M[a][i] - M[ref][i] for i in s]) / max(1e-6, np.mean([M['F'][i] - M[ref][i] for i in s])))
out = {}
print('== validity')
agree = lambda a, b, qs: np.mean([int(np.argmax(a[i])) == int(np.argmax(b[i])) for i in qs])
lgF = {i: Q[i]['R']['F']['lg'] for i in ids}; lgA = {i: Q[i]['R']['A_stream']['lg'] for i in ids}; lgAm = {i: Q[i]['R']['A_mask']['lg'] for i in ids}
q51 = [i for i in ids if i in r51]
print('F vs ovo-51 F agree %.3f (n %d); A_stream vs ovo-51 A %.3f' % (agree(lgF, {i: r51[i]['lgF'] for i in q51}, q51), len(q51), agree(lgA, {i: r51[i]['lgA'] for i in q51}, q51)))
print('A_mask vs A_stream agree: all %.3f, lost47 %.3f, control47 %.3f' % (agree(lgAm, lgA, ids), agree(lgAm, lgA, G['lost47']), agree(lgAm, lgA, G['control47'])))
print('useG check max rel err %.2e' % max(VID[v]['useG_check'] for v in vids))
for g in ('lost47', 'control47', 'reverse'):
    print(g, 'n', len(G[g]), 'F right', int(sum(C['F'][i] for i in G[g])), 'A_stream right', int(sum(C['A_stream'][i] for i in G[g])))
print('== accuracy per reading (correct count / n), groups:', {k: len(v) for k, v in G.items()})
tab = []
for nm in ['F', 'A_stream', 'A_mask', 'topsum', 'head_self', 'head_shuf1', 'head_shuf2', 'head_shuf', 'head_rand', 'head_global', 'head_self_evswap',
           'ps05_w', 'ps05_nw', 'ps05_shuf', 'ps0_w', 'ps0_nw']:
    r = {g: round(float(np.sum([C[nm][i] for i in G[g] if i in C[nm]])), 2) for g in G}; r['reading'] = nm
    r['n_missing'] = sum(1 for i in ids if i not in C[nm])
    r['margin_lost47'] = round(float(np.mean([M[nm][i] for i in G['lost47']])), 3); tab.append(r)
    print(nm.ljust(18), ' '.join(f'{g}={r[g]:g}' for g in G), 'mean margin lost47 %.3f' % r['margin_lost47'], 'missing', r['n_missing'])
out['acc'] = tab
def comp(a, b, groups=('lost47', 'lost47_strict', 'strict_all', 'control47', 'reverse', 'right', 'all')):
    res = {}
    for g in groups:
        qs = [i for i in G[g] if i in C[a] and i in C[b]]
        if not qs: continue
        dc = dcorr(a, b, qs); dm = dmarg(a, b, qs)
        fix = sum(1 for i in qs if C[a][i] > C[b][i]); brk = sum(1 for i in qs if C[a][i] < C[b][i])
        res[g] = dict(dcorr=[round(x, 2) for x in dc], dmargin=[round(x, 3) for x in dm], up=fix, down=brk)
        print(f'  {a} - {b} | {g} (n {len(qs)}): correct {fmt(dc, 1)}, margin {fmt(dm)}; better {fix} / worse {brk}')
    return res
print('== ovo-56 comparisons'); out['c56'] = {}
for a, b in [('head_self', 'A_mask'), ('head_self', 'head_shuf'), ('head_self', 'head_shuf1'), ('head_self', 'head_shuf2'), ('head_self', 'head_self_evswap'),
             ('head_self', 'topsum'), ('topsum', 'A_mask'), ('head_shuf', 'A_mask'), ('head_rand', 'A_mask'), ('head_global', 'A_mask'), ('head_global', 'head_self'),
             ('A_mask', 'A_stream'), ('head_shuf1', 'head_shuf2')]:
    out['c56'][f'{a}-{b}'] = comp(a, b)
print('== recovery of the full-KV margin gap on lost47 (ref A_mask)')
out['recov'] = {}
for nm in ['topsum', 'head_self', 'head_shuf', 'head_rand', 'head_global', 'head_self_evswap', 'ps05_w', 'ps05_nw', 'ps05_shuf', 'ps0_w', 'ps0_nw']:
    r = recov(nm, 'A_mask', G['lost47']); out['recov'][nm] = [round(x, 3) for x in r]; print('  ', nm.ljust(18), fmt(r, 3))
print('== ovo-57 comparisons (seed means)'); out['c57'] = {}
for a, b in [('ps05_w', 'ps05_nw'), ('ps05_w', 'ps05_shuf'), ('ps05_w', 'A_mask'), ('ps05_nw', 'A_mask'), ('ps0_w', 'ps0_nw'), ('ps05_w', 'ps0_w'), ('ps05_nw', 'ps0_nw'), ('ps05_w', 'topsum')]:
    out['c57'][f'{a}-{b}'] = comp(a, b)
print('== seed-to-seed flip rate (lost47 / all)')
for base in ('ps05_w', 'ps05_nw', 'ps0_w'):
    for g in ('lost47', 'all'):
        fl = np.mean([C[f'{base}_s0'][i] != C[f'{base}_s1'][i] for i in G[g]] + [C[f'{base}_s1'][i] != C[f'{base}_s2'][i] for i in G[g]])
        print(f'  {base} {g}: {fl:.3f}')
fl = np.mean([C['head_shuf1'][i] != C['head_shuf2'][i] for i in G['lost47']]); print('  head_shuf1 vs shuf2 lost47: %.3f' % fl)
# attention shares of the last query (mean over layers and query heads), evidence / old part
def share(nm, i, kind):   # kind 0 ev, 1 old, 2 recent
    sh = Q[i]['R'][nm]['sh']; return float(np.mean([np.mean(sh[str(li)][kind]) for li in sh]))
def share_l(nm, i, kind, layers): sh = Q[i]['R'][nm]['sh']; return float(np.mean([np.mean(sh[str(li)][kind]) for li in layers]))
print('== attention shares (last query; mean over 8 layers x 16 heads); |reading - F| on lost47')
out['share'] = {}
for nm in ['F', 'A_stream', 'A_mask', 'topsum', 'head_self', 'head_shuf1', 'head_rand', 'ps05_w_s0', 'ps05_nw_s0', 'ps05_shuf_s0', 'ps0_w_s0', 'ps0_nw_s0']:
    r = {}
    for g in ('lost47', 'control47'):
        ev = np.mean([share(nm, i, 0) for i in G[g]]); od = np.mean([share(nm, i, 1) for i in G[g]])
        dev_ev = boot(G[g], lambda s: np.mean([abs(share(nm, i, 0) - share('F', i, 0)) for i in s]))
        dev_old = np.mean([abs(share(nm, i, 1) - share('F', i, 1)) for i in G[g]])
        ev1523 = np.mean([share_l(nm, i, 0, ['15', '19', '23']) for i in G[g]])
        r[g] = dict(ev=round(ev, 4), old=round(od, 4), ev_15_23=round(ev1523, 4), absdev_ev=[round(x, 4) for x in dev_ev], absdev_old=round(dev_old, 4))
    out['share'][nm] = r; print('  ', nm.ljust(14), r['lost47'], '| ctrl', r['control47']['ev'], r['control47']['old'])
print('== selection structure per video (means over 20 videos)')
st = {k: np.mean([VID[v]['stats'][k]['cover'] for v in vids]) for k in ('A_mask', 'topsum', 'head_self', 'head_shuf1', 'head_rand')}
print('  cover (share of old tokens in >=1 cell):', {k: round(x, 4) for k, x in st.items()})
for k in ('A_mask', 'head_self', 'head_shuf1', 'head_rand'):
    print('  ', k, 'k_mean %.2f' % np.mean([VID[v]['stats'][k]['k_mean'] for v in vids]), 'jaccard within layer %.3f across layers %.3f' % (
        np.mean([VID[v]['stats'][k]['jac_within_layer'] for v in vids]), np.mean([VID[v]['stats'][k]['jac_across_layers'] for v in vids])))
kh = np.sum([VID[v]['stats']['head_self']['k_hist'] for v in vids], 0); print('  head_self k histogram (1..32):', kh.tolist())
print('  head_self tokens also in A: %.3f' % np.mean([VID[v]['stats']['head_self_in_A_frac'] for v in vids]))
mc = np.mean([VID[v]['stats']['laterUse_mass_per_cell'] for v in vids], 0); print('  later-use mass share per cell (layer x head):', np.round(mc.reshape(8, 4), 3).tolist())
gc = np.mean([VID[v]['stats']['head_global_cells'] for v in vids], 0); K_ = np.mean([VID[v]['K'] for v in vids]); print('  head_global cells / K per cell:', np.round(gc.reshape(8, 4) / K_, 2).tolist())
for gn in ('ps05', 'ps0'):
    b = [VID[v]['stats'][f'{gn}_s0_bias'] for v in vids]
    print(f'  {gn} bias median {np.mean([x["median"] for x in b]):.2f} max {np.mean([x["max"] for x in b]):.2f} frac>0 {np.mean([x["frac_pos"] for x in b]):.3f} sum of weights / Nold {np.mean([x["sumw"] / x["Nold"] for x in b]):.3f} overlap with A {np.mean([x["inA"] for x in b]):.3f}')
print('  Nold mean %.0f, K mean %.0f, K/Nold %.4f' % (np.mean([VID[v]['Nold'] for v in vids]), K_, np.mean([VID[v]['K'] / VID[v]['Nold'] for v in vids])))
print('== evidence retention per question (lost47 / control47 means)')
out['cov'] = {}
for k in ('A_mask', 'topsum', 'head_self', 'head_shuf1', 'head_rand', 'ps05_s0', 'ps0_s0'):
    r = {}
    for g in ('lost47', 'control47'):
        cv = [Q[i]['cov'].get(k) for i in G[g] if Q[i]['cov'].get(k) is not None]
        r[g] = {f: round(float(np.mean([c[f] for c in cv])), 4) for f in cv[0]} if cv else None
        if r[g] and 'ev_cells_per_layer' in r[g]: pass
        if cv and 'cells_with_ev' in cv[0]:
            r[g]['cells_with_ev'] = round(float(np.mean([c['cells_with_ev'] for c in cv])), 2); r[g]['no_cell'] = int(sum(c['cells_with_ev'] == 0 for c in cv))
            r[g]['ev_cells_per_layer'] = np.round(np.mean([c['ev_cells_per_layer'] for c in cv], 0), 2).tolist()
    out['cov'][k] = r; print('  ', k.ljust(10), r)
# does head_self fix more where its evidence coverage rose? (lost47)
d_cov = {i: (Q[i]['cov']['head_self'] or {}).get('ev_tok_any', 0) - (Q[i]['cov']['A_mask'] or {}).get('ev_tok_any', 0) for i in G['lost47']}
fixed = [i for i in G['lost47'] if C['head_self'][i] > C['A_mask'][i]]; rest = [i for i in G['lost47'] if i not in fixed]
print('  evidence coverage gain head_self - A_mask: fixed %.3f (n %d) vs rest %.3f (n %d)' % (np.mean([d_cov[i] for i in fixed]) if fixed else np.nan, len(fixed), np.mean([d_cov[i] for i in rest]), len(rest)))
pq = pd.DataFrame([dict(id=i, video=vof[i], task=Q[i]['task'], gt=Q[i]['gt'], **{f'grp_{g}': int(i in G[g]) for g in G},
                        **{f'c_{nm}': C[nm].get(i, np.nan) for nm in C}, **{f'm_{nm}': round(M[nm].get(i, np.nan), 4) for nm in M}) for i in ids])
pq.to_csv(f'{OUTD}/an56_perq.csv', index=False); json.dump(out, open(f'{OUTD}/an56_summary.json', 'w'), indent=1)
print('GPU sec stream+prefill %.0f' % sum(VID[v]['sec_stream'] + VID[v]['sec_prefill'] for v in vids), 'answer sec %.0f' % sum(Q[i]['sec_q'] for i in ids))
