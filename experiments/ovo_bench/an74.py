"""ovo-74 summary: held-out CE (nat) per condition, conditional information with video-cluster bootstrap 95% CI
(2,000, seed 0), masked 3-way readout (excluding the option the model picked with its own clip), learning curves."""
import json, numpy as np, csv, sys
sys.argv = ['x', 'none']; import probe74 as P
P.init(); D = P.D; OD = P.OD; out = json.load(open(f'{OD}/oof74.json'))
LOG4 = np.log(4.0); LOG3 = np.log(3.0)
uv, vi_all = np.unique(D['vid'], return_inverse=True)
rng = np.random.default_rng(0); BW = np.stack([np.bincount(rng.integers(0, len(uv), len(uv)), minlength=len(uv)) for _ in range(2000)]).astype(float)
cC = (D['lgC'].argmax(1) == D['y']); GR = {'right_right': (D['grp'] == 'right') & cC, 'D2_wrong': (D['grp'] == 'D2') & ~cC}
def boot(val, m):
    s = np.bincount(vi_all[m], weights=val[m], minlength=len(uv)); c = np.bincount(vi_all[m], minlength=len(uv)).astype(float)
    bs = (BW @ s) / np.maximum(BW @ c, 1); return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def full(reg, vals):
    v = np.full(len(D['y']), np.nan); v[P.REG[reg]()] = vals; return v
def get(reg, L, cond, fam, ntr=None, rep=0):
    o = out['|'.join(map(str, (reg, L, cond, fam, ntr, rep)))]; Pm = np.array(o['P']); y = np.array(o['y']); return Pm, y
def ce_of(Pm, y): return -np.log(Pm[np.arange(len(y)), y] + 1e-12)
def ce3(Pm, reg):
    """3-way CE of true label after removing the option the model chose with its own clip (only rows where it chose wrong)."""
    m = P.REG[reg](); ch = D['chC'][m]; y = D['y'][m]; Q = Pm.copy(); Q[np.arange(len(y)), ch] = 0; Q /= Q.sum(1, keepdims=True)
    return -np.log(Q[np.arange(len(y)), y] + 1e-12), (Q.argmax(1) == y).astype(float)
f = lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'
rows = []
# position prior (label frequency fitted on training folds, pooled)
fid = P.fold_ids(D['vid'], 5, 0); pp = np.zeros(len(D['y']))
for k in range(5):
    fr = (np.bincount(D['y'][fid != k], minlength=4) + 1) / ((fid != k).sum() + 4); pp[fid == k] = -np.log(fr[D['y'][fid == k]])
print('PRIOR uniform log4 = %.4f; position prior held-out CE: ' % LOG4 + ', '.join(f'{g} {np.nanmean(pp[m]):.4f}' for g, m in GR.items()))
# model's own final logits, masked 3-way (reference)
for nm, lg in [('C', D['lgC']), ('O', D['lgO'])]:
    c3, a3 = ce3(P.softmax(lg.astype(float)), 'pooled'); m = GR['D2_wrong']
    print(f'MODEL_LOGITS masked3 {nm}: D2_wrong CE3 {c3[m].mean():.4f} acc3 {a3[m].mean():.3f}')
c3C, a3C = ce3(P.softmax(D['lgC'].astype(float)), 'pooled'); c3O, a3O = ce3(P.softmax(D['lgO'].astype(float)), 'pooled')
print('MODEL_LOGITS masked3 D2_wrong CE3(O)-CE3(C)', f(boot(c3O - c3C, GR['D2_wrong'])), 'acc3 C-O', f(boot(a3C - a3O, GR['D2_wrong'])))
print()
hdr = 'regime fam L group n | CE_C CE_O CE_E CE_shuf | acc_C acc_O | prior-C | O-C (content) | E-C | shuf-C (selectivity) | D2_wrong masked3: CE3_C CE3_O, O-C, acc3_C acc3_O'
print('MAIN', hdr)
for reg, grs in [('pooled', ['right_right', 'D2_wrong']), ('D2only', ['D2_wrong']), ('rightonly', ['right_right'])]:
    for fam in ['lin', 'mlp']:
        for L in P.LAYERS:
            CE = {}; ACC = {}; PM = {}
            for cond in P.CONDS:
                Pm, y = get(reg, L, cond, fam); CE[cond] = full(reg, ce_of(Pm, y)); ACC[cond] = full(reg, (Pm.argmax(1) == y).astype(float)); PM[cond] = Pm
            CE['S'] = (CE['S0'] + CE['S1'] + CE['S2']) / 3
            for gname in grs:
                m = GR[gname]
                r = dict(regime=reg, fam=fam, layer=L, group=gname, n=int(m.sum()), CE_C=np.nanmean(CE['C'][m]), CE_O=np.nanmean(CE['O'][m]), CE_E=np.nanmean(CE['E'][m]), CE_S=np.nanmean(CE['S'][m]),
                         acc_C=np.nanmean(ACC['C'][m]), acc_O=np.nanmean(ACC['O'][m]))
                r['prior_minus_C'] = boot(LOG4 - CE['C'], m); r['O_minus_C'] = boot(CE['O'] - CE['C'], m); r['E_minus_C'] = boot(CE['E'] - CE['C'], m); r['S_minus_C'] = boot(CE['S'] - CE['C'], m)
                s = f"MAIN {reg} {fam} {L} {gname} {r['n']} | {r['CE_C']:.3f} {r['CE_O']:.3f} {r['CE_E']:.3f} {r['CE_S']:.3f} | {r['acc_C']:.3f} {r['acc_O']:.3f} | {f(r['prior_minus_C'])} | {f(r['O_minus_C'])} | {f(r['E_minus_C'])} | {f(r['S_minus_C'])}"
                if gname == 'D2_wrong':
                    a, aa = ce3(PM['C'], reg); b, bb = ce3(PM['O'], reg); a, aa, b, bb = [full(reg, v) for v in (a, aa, b, bb)]
                    r['CE3_C'] = np.nanmean(a[m]); r['CE3_O'] = np.nanmean(b[m]); r['m3_O_minus_C'] = boot(b - a, m); r['acc3_C'] = np.nanmean(aa[m]); r['acc3_O'] = np.nanmean(bb[m])
                    s += f" | {r['CE3_C']:.3f} {r['CE3_O']:.3f}, {f(r['m3_O_minus_C'])}, {r['acc3_C']:.3f} {r['acc3_O']:.3f}"
                print(s); rows.append(r)
print()
print('LC regime fam L group | n_train: mean O-C content info (nat) [CI at full] ; prior-C ; extrapolation of O-C at 1000 / 3000 (linear in log n)')
lc_rows = []
for reg, sizes, grs in [('pooled', [100, 200], ['right_right', 'D2_wrong']), ('D2only', [50, 100], ['D2_wrong'])]:
    ntr_full = int(round(np.mean([(P.fold_ids(D['vid'][P.REG[reg]()], 5, 0) != k).sum() for k in range(5)])))
    for fam in ['lin', 'mlp']:
        for L in P.LAYERS:
            for gname in grs:
                m = GR[gname]; pts = []; pts2 = []
                for s_ in sizes:
                    d = []; d2 = []
                    for rep in range(3):
                        PC, y = get(reg, L, 'C', fam, s_, rep); PO, _ = get(reg, L, 'O', fam, s_, rep)
                        d.append(np.nanmean(full(reg, ce_of(PO, y) - ce_of(PC, y))[m])); d2.append(np.nanmean(full(reg, LOG4 - ce_of(PC, y))[m]))
                    pts.append((s_, np.mean(d))); pts2.append((s_, np.mean(d2)))
                PC, y = get(reg, L, 'C', fam); PO, _ = get(reg, L, 'O', fam)
                bf = boot(full(reg, ce_of(PO, y) - ce_of(PC, y)), m); pts.append((ntr_full, bf[0])); pts2.append((ntr_full, np.nanmean(full(reg, LOG4 - ce_of(PC, y))[m])))
                xs = np.log([p[0] for p in pts]); ys = np.array([p[1] for p in pts]); sl, ic = np.polyfit(xs, ys, 1)
                ex = (ic + sl * np.log(1000), ic + sl * np.log(3000))
                print(f"LC {reg} {fam} {L} {gname} | " + ' '.join(f'{n}:{v:+.3f}' for n, v in pts) + f' [full CI {bf[1]:+.3f}, {bf[2]:+.3f}] ; ' + ' '.join(f'{n}:{v:+.3f}' for n, v in pts2) + f' ; slope/log n {sl:+.3f} -> {ex[0]:+.3f} / {ex[1]:+.3f}')
                lc_rows.append(dict(regime=reg, fam=fam, layer=L, group=gname, pts=pts, prior_pts=pts2, slope=sl, ex1000=ex[0], ex3000=ex[1]))
l2c = {}
for k, o in out.items():
    if k.split('|')[3] == 'lin' and k.split('|')[4] == 'None': l2c.setdefault(k.split('|')[2][0], []).extend(o['l2'])
print('L2 chosen counts by cond:', {c: {g: v.count(g) for g in sorted(set(v))} for c, v in l2c.items()})
def ser(x): return [float(u) for u in x] if isinstance(x, tuple) else (float(x) if isinstance(x, (np.floating, float)) else x)
json.dump(dict(main=[{k: ser(v) for k, v in r.items()} for r in rows], lc=[{k: (ser(v) if not isinstance(v, list) else v) for k, v in r.items()} for r in lc_rows]), open(f'{OD}/summary74.json', 'w'), default=float, indent=0)
print('AN_DONE')

