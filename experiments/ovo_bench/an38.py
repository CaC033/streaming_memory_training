"""ovo-38 analysis (full mode). usage: python an38.py results/r38 [glob]  -> results/r38/an38_*.csv/json, prints summary."""
import sys, os, json, glob, math, numpy as np, csv
D = sys.argv[1]; PAT = sys.argv[2] if len(sys.argv) > 2 else 'full_p*.jsonl'
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
FULL = [3, 7, 11, 15, 19, 23, 27, 31]; NL = 32; rng0 = np.random.default_rng(0)
rows = {}
for f in sorted(glob.glob(f'{D}/{PAT}')):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        rows.setdefault(r['id'], r)
BADSPAN = {1599, 3479, 3485, 2810}   # LVBench evidence start > end (annotation defect); excluded
rows = [r for r in rows.values() if r['id'] not in BADSPAN]; print('questions', len(rows), '(inverted-span questions excluded)')
def m(lg, gt): lg = np.asarray(lg, float); return lg[gt] - np.max(np.delete(lg, gt))
def mL(lens, gt): L = np.asarray(lens, float); return L[:, gt] - np.max(np.delete(L, gt, 1), 1)
def boot(vals, vids, fn=np.mean, B=2000, seed=0):
    vals = np.asarray(vals, float); vids = np.asarray(vids); u = np.unique(vids); idx = {v: np.where(vids == v)[0] for v in u}; rg = np.random.default_rng(seed); out = []
    for _ in range(B):
        s = np.concatenate([idx[v] for v in rg.choice(u, len(u))]); out.append(fn(vals[s]) if vals.ndim == 1 else fn(vals[s]))
    return float(fn(vals)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
def ratio_boot(num, den, vids, B=2000):
    num, den = np.asarray(num, float), np.asarray(den, float); vids = np.asarray(vids); u = np.unique(vids); idx = {v: np.where(vids == v)[0] for v in u}; rg = np.random.default_rng(0); out = []
    for _ in range(B):
        s = np.concatenate([idx[v] for v in rg.choice(u, len(u))]); out.append(num[s].mean() / den[s].mean())
    return float(num.mean() / den.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
F3 = lambda t: '%.2f [%.2f, %.2f]' % t
# ---- A. reproduction against ovo-03 full KV
ref = {}
for f in sorted(glob.glob(f'{B}/results/lvb_main/full_use_b0_M8192*.jsonl') + glob.glob(f'{B}/results/lvb_topup/full_use_b0_M8192*.jsonl')):
    if os.path.isdir(f): continue
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r.get('kind') == 'q' and r.get('reading') == 'main': ref.setdefault(r['id'], r['logits'])
both = [r for r in rows if r['id'] in ref]
agree = np.mean([int(np.argmax(r['lgF']) == np.argmax(ref[r['id']])) for r in both]); dmax = np.array([np.max(np.abs(np.array(r['lgF']) - np.array(ref[r['id']]))) for r in both])
print(f'A. reproduction: {len(both)} q with ovo-03 rows; prediction agreement {agree:.3f}; |logit diff| median {np.median(dmax):.3f} max {dmax.max():.3f}')
# ---- B. in-run groups
for r in rows:
    gt = r['gt']; r['F'] = int(np.argmax(r['lgF']) == gt); r['C'] = int(np.argmax(r['lgC']) == gt); r['O'] = int(np.argmax(r['lgO']) == gt); r['Q'] = int(np.argmax(r['lgQ']) == gt)
    r['mF'], r['mC'], r['mO'], r['mQ'] = (m(r[f'lg{k}'], gt) for k in 'FCOQ')
    r['g'] = 'D1run' if (not r['F'] and r['C']) else ('rightrun' if (r['F'] and r['C'] and r['grp'] == 'right') else 'other')
tab = {}
for r in rows: tab.setdefault(r['grp'], {}).setdefault((r['F'], r['C']), 0); tab[r['grp']][(r['F'], r['C'])] += 1
print('B. original group x (F right, C right):', {g: {f'F{k[0]}C{k[1]}': v for k, v in sorted(t.items())} for g, t in tab.items()})
acc = {k: np.mean([r[k] for r in rows]) for k in 'FCOQ'}; print('   accuracy F C O Q', {k: round(v, 3) for k, v in acc.items()})
# ---- C. patching
sw = [r for r in rows if 'sweep' in r]
for r in sw:
    s = r['sweep']; gt = r['gt']
    r['sane'] = dict(allcomp=float(np.max(np.abs(np.array(s['C>F all components']) - np.array(r['lgC'])))), self=float(np.max(np.abs(np.array(s['F>F self all components']) - np.array(r['lgF'])))),
                     again=float(np.max(np.abs(np.array(s['F again']) - np.array(r['lgF'])))), b31=float(np.max(np.abs(np.array(s['C>F block 31']) - np.array(r['lgC'])))))
print('C. sanity max |diff| over sweeps:', {k: round(max(r['sane'][k] for r in sw), 3) for k in ['allcomp', 'self', 'again', 'b31']} if sw else None)
names = list(sw[0]['sweep']) if sw else []
pat = []
for grp in ['D1run', 'rightrun']:
    G = [r for r in sw if r['g'] == grp and (r['role'] == ('inrun_D1' if grp == 'D1run' else 'control'))]
    if not G: continue
    vids = [r['video'] for r in G]; den = [r['mC'] - r['mF'] for r in G]
    for nm in names:
        mp = [m(r['sweep'][nm], r['gt']) for r in G]
        if nm.startswith('F>C'): num = [r['mC'] - x for r, x in zip(G, mp)]; flip = np.mean([int(np.argmax(r['sweep'][nm]) != r['gt']) for r in G])
        else: num = [x - r['mF'] for r, x in zip(G, mp)]; flip = np.mean([int(np.argmax(r['sweep'][nm]) == r['gt']) for r in G])
        rec = ratio_boot(num, den, vids) if grp == 'D1run' else (float('nan'),) * 3
        dm = boot(num, vids)
        pat.append(dict(group=grp, n=len(G), nvid=len(set(vids)), name=nm, recovery=rec[0], rec_lo=rec[1], rec_hi=rec[2], dmargin=dm[0], dm_lo=dm[1], dm_hi=dm[2], flip_rate=flip))
    print(f'   {grp}: n={len(G)} videos={len(set(vids))} mean mF={np.mean([r["mF"] for r in G]):.2f} mC={np.mean([r["mC"] for r in G]):.2f}')
with open(f'{D}/an38_patch.csv', 'w', newline='') as fo:
    w = csv.DictWriter(fo, fieldnames=list(pat[0]) if pat else ['x'], lineterminator='\n'); w.writeheader(); [w.writerow(p) for p in pat]
KEY = ['C>F attn all', 'O>F attn all', 'C>F lin all', 'O>F lin all', 'C>F mlp all', 'C>F state all', 'O>F state all', 'Q>F state all', 'C>F attn+state'] + [f'C>F attn {l}' for l in FULL] + \
      [f'C>F lin g{i}' for i in range(4)] + [f'C>F state g{i}' for i in range(4)] + ['F>C attn all', 'F>C lin all', 'F>C state all', 'F>C mlp all'] + [f'F>C attn {l}' for l in FULL]
for p in pat:
    if p['group'] == 'D1run' and p['name'] in KEY: print('   D1 %-16s recovery %s  flip %.2f' % (p['name'], F3((p['recovery'], p['rec_lo'], p['rec_hi'])), p['flip_rate']))
curve = {}
for p in pat:
    if p['group'] == 'D1run' and ' block' in p['name']:
        k, l = p['name'].rsplit(' ', 1); curve.setdefault(k, {})[int(l)] = (p['recovery'], p['rec_lo'], p['rec_hi'])
for k, d in curve.items(): print('   curve', k, ' '.join('%d:%.2f' % (l, d[l][0]) for l in sorted(d)))
# ---- D. attention on evidence (F run), all questions
def att_rows():
    out = []
    for r in rows:
        f = f'{D}/npz/{r["id"]}_full.npz'
        if not os.path.exists(f): continue
        z = np.load(f); nC = r['nC']; ntok = z['ntokF'][:nC].astype(float); e0, e1 = r['evk']; evk = np.arange(e0, e1 + 1)
        rg = np.random.default_rng(r['id']); L = len(evk); far = [s for s in range(0, nC - L) if s + L <= e0 - 30 or s >= e1 + 30]
        plc = [np.arange(s, s + L) for s in rg.choice(far, min(20, len(far)), replace=False)] if far else []
        res = {}
        for which in ('last', 'mean'):
            A = z[f'attF_{which}'].astype(float)          # (8, 16, nC+2)
            ch = A[:, :, :nC]; ctx = ch.sum(-1, keepdims=True) + 1e-12; share = ntok / ntok.sum()
            enr = lambda idx: (ch[:, :, idx].sum(-1) / ctx[..., 0]) / share[idx].sum()
            AC = z[f'attC_{which}'].astype(float); kc0 = r['ks'][0]; evc = np.arange(e0 - kc0, e1 - kc0 + 1); nCc = r['ks'][1] - kc0 + 1
            res[which + '_abs'] = dict(F=A[:, :, evk].sum(-1), C=AC[:, :, evc].sum(-1), Fsink=A[:, :, nC], Csink=AC[:, :, nCc], Fctx=ch.sum(-1), Cctx=AC[:, :, :nCc].sum(-1))
            res[which] = dict(ev=enr(evk), plc=np.mean([enr(p) for p in plc], 0) if plc else np.full((8, 16), np.nan),
                              loc=enr(np.arange(max(0, e0 - 4), min(nC, e1 + 5))), sink=A[:, :, nC], suf=A[:, :, nC + 1],
                              rank=np.array([[np.mean(ch[li, h, :] / ntok < ch[li, h, evk].max() / ntok[evk[ch[li, h, evk].argmax()]]) for h in range(16)] for li in range(8)]))
        out.append((r, res))
    return out
AR = att_rows(); print('D. attention rows', len(AR))
def heads_loo(group_right, which='last', k=8):
    """per-video leave-out selection of top-k evidence heads on right questions; returns dict video -> head mask"""
    vids = sorted({r['video'] for r, _ in AR}); sel = {}
    for v in vids:
        X = [np.log(res[which]['ev'] + 1e-6) - np.log(res[which]['plc'] + 1e-6) for r, res in group_right if r['video'] != v]
        mu = np.nanmean(X, 0).ravel(); top = np.argsort(-mu)[:k]; msk = np.zeros(128, bool); msk[top] = True; sel[v] = msk.reshape(8, 16)
    return sel
RIGHT = [(r, res) for r, res in AR if r['grp'] == 'right' and r['F'] == 1]
att_out = {}
for which in ('last', 'mean'):
    sel = heads_loo(RIGHT, which)
    per = []
    for r, res in AR:
        msk = sel[r['video']]; ev = np.log(res[which]['ev'][msk] + 1e-6).mean(); pl = np.log(res[which]['plc'][msk] + 1e-6).mean()
        ab = res[which + '_abs']
        per.append(dict(id=r['id'], video=r['video'], grp=r['grp'], g=r['g'], F=r['F'], C=r['C'], log_enr_ev=ev, log_enr_plc=pl,
                        abs_ev_F=float(ab['F'][msk].mean()), abs_ev_C=float(ab['C'][msk].mean()), sink_F=float(ab['Fsink'][msk].mean()), ctx_F=float(ab['Fctx'][msk].mean()), ctx_C=float(ab['Cctx'][msk].mean()),
                        log_enr_ev_all=float(np.log(res[which]['ev'] + 1e-6).mean()), rank_top=float(res[which]['rank'][msk].mean()),
                        sink=float(res[which]['sink'][msk].mean())))
    att_out[which] = per
    for gname, flt in [('D1run', lambda p: p['g'] == 'D1run'), ('right (F right)', lambda p: p['grp'] == 'right' and p['F'] == 1), ('D2 orig', lambda p: p['grp'] == 'D2'),
                       ('F wrong, C wrong', lambda p: p['F'] == 0 and p['C'] == 0)]:
        P_ = [p for p in per if flt(p)]
        if len(P_) < 3: continue
        e = boot([p['log_enr_ev'] for p in P_], [p['video'] for p in P_]); P2 = [p for p in P_ if np.isfinite(p['log_enr_plc'])]; pl = boot([p['log_enr_ev'] - p['log_enr_plc'] for p in P2], [p['video'] for p in P2])
        aF = boot([p['abs_ev_F'] for p in P_], [p['video'] for p in P_]); aC = boot([p['abs_ev_C'] for p in P_], [p['video'] for p in P_])
        print(f'      absolute attention mass on evidence at evidence heads: full KV {F3(aF)}  clip {F3(aC)}; context share full KV {np.mean([p["ctx_F"] for p in P_]):.3f} clip {np.mean([p["ctx_C"] for p in P_]):.3f}')
        print(f'   [{which}] {gname:18s} n={len(P_):3d} evidence heads: log enrichment {F3(e)} (x{math.exp(e[0]):.1f}); minus placebo {F3(pl)}; evidence rank pct {np.mean([p["rank_top"] for p in P_]):.3f}')
    for li_i, li in enumerate(FULL):
        pass
    msk_all = np.mean([sel[v] for v in sel], 0); top = np.argwhere(msk_all > 0.5); print(f'   [{which}] heads chosen in >50% of folds:', [(FULL[a], b) for a, b in top])
# D1 minus right difference (pooled bootstrap over videos)
for which in ('last', 'mean'):
    per = att_out[which]; d1 = [p for p in per if p['g'] == 'D1run']; rt = [p for p in per if p['grp'] == 'right' and p['F'] == 1]
    vals = [p['log_enr_ev'] for p in d1 + rt]; lab = np.array([1] * len(d1) + [0] * len(rt)); vids = np.array([p['video'] for p in d1 + rt]); vals = np.array(vals)
    u = np.unique(vids); rg = np.random.default_rng(0); out = []
    for _ in range(2000):
        s = np.concatenate([np.where(vids == v)[0] for v in rg.choice(u, len(u))]); a, b = vals[s][lab[s] == 1], vals[s][lab[s] == 0]
        if len(a) and len(b): out.append(a.mean() - b.mean())
    dd = vals[lab == 1].mean() - vals[lab == 0].mean(); print(f'   [{which}] D1run minus right log enrichment {dd:.2f} [{np.percentile(out, 2.5):.2f}, {np.percentile(out, 97.5):.2f}] -> ratio x{math.exp(dd):.2f}')
json.dump(att_out, open(f'{D}/an38_att.json', 'w'))
# per layer x head mean log enrichment (last token) for right and D1
LH = {}
for gname, flt in [('right', lambda r: r['grp'] == 'right' and r['F'] == 1), ('D1run', lambda r: r['g'] == 'D1run')]:
    X = np.array([np.log(res['last']['ev'] + 1e-6) - np.log(res['last']['plc'] + 1e-6) for r, res in AR if flt(r)]); LH[gname] = np.nanmean(X, 0).tolist() if len(X) else None
json.dump(LH, open(f'{D}/an38_att_layerhead.json', 'w'))
# ---- E. logit lens
def lens_class(r, run='F'):
    ml = mL(r[f'lens{run}'], r['gt']); win = ml[16:30] > 0; formed = any(win[i] and win[i + 1] for i in range(len(win) - 1)); final = ml[-1] > 0
    pos = np.where(ml[:31] > 0)[0]; flip = int(pos[-1] + 1) if (formed and not final and len(pos)) else None
    return formed, final, flip
LS = []
for r in rows:
    for run in 'FCOQ':
        fo_, fi_, fl_ = lens_class(r, run); LS.append(dict(id=r['id'], video=r['video'], g=r['g'], grp=r['grp'], run=run, formed=int(fo_), final=int(fi_), flip_layer=fl_))
def frac(flt):
    X = [x for x in LS if flt(x)]
    return len(X), (boot([x['formed'] and not x['final'] for x in X], [x['video'] for x in X]) if X else None)
for lab, flt in [('D1run, full KV', lambda x: x['g'] == 'D1run' and x['run'] == 'F'), ('other-video clip, final wrong', lambda x: x['run'] == 'O' and not x['final']),
                 ('question only, final wrong', lambda x: x['run'] == 'Q' and not x['final']), ('right orig, full KV wrong', lambda x: x['grp'] == 'right' and x['run'] == 'F' and not x['final']),
                 ('D2 orig, clip wrong', lambda x: x['grp'] == 'D2' and x['run'] == 'C' and not x['final']), ('D2 orig, full KV wrong', lambda x: x['grp'] == 'D2' and x['run'] == 'F' and not x['final'])]:
    n, b = frac(flt)
    if b: print(f'E. formed-then-overwritten {lab:32s} n={n:3d} {F3(b)}')
fl = [x['flip_layer'] for x in LS if x['g'] == 'D1run' and x['run'] == 'F' and x['flip_layer'] is not None]; print('   D1run flip layers', sorted(fl))
D1 = [r for r in rows if r['g'] == 'D1run']
print('   D1run: final full-KV pick == question-only pick %d/%d; == other-video pick %d/%d' % (sum(int(np.argmax(r['lgF']) == np.argmax(r['lgQ'])) for r in D1), len(D1),
      sum(int(np.argmax(r['lgF']) == np.argmax(r['lgO'])) for r in D1), len(D1)))
json.dump(LS, open(f'{D}/an38_lens_class.json', 'w'))
# lens curves + prior pull
CUR = {}
for gname, flt in [('D1run', lambda r: r['g'] == 'D1run'), ('right', lambda r: r['grp'] == 'right' and r['F'] and r['C']), ('D2', lambda r: r['grp'] == 'D2'), ('D2_Cwrong', lambda r: r['grp'] == 'D2' and not r['C'])]:
    G = [r for r in rows if flt(r)]
    if not G: continue
    vids = [r['video'] for r in G]; CUR[gname] = {'n': len(G)}
    for run in 'FCOQ': CUR[gname][run] = np.mean([mL(r[f'lens{run}'], r['gt']) for r in G], 0).tolist()
    for run in 'FC':
        d = np.array([mL(r[f'lens{run}'], r['gt']) - mL(r['lensQ'], r['gt']) for r in G]); CUR[gname][f'pull_{run}'] = d.mean(0).tolist()
        CUR[gname][f'pull_{run}_ci'] = [boot(d[:, l], vids)[1:] for l in range(NL)]
    # Q-pick option support in F (per layer): lens score of question-only pick minus best other option
    qp = [int(np.argmax(r['lgQ'])) for r in G]
    CUR[gname]['qpick_F'] = np.mean([mL(r['lensF'], q) for r, q in zip(G, qp)], 0).tolist()
    for run in 'FC':
        print(f'F. prior pull {gname:9s} n={len(G):3d} run {run}: margin(run) - margin(question only) at layers 19/23/27/31 = ' +
              ' '.join('%.2f[%.2f,%.2f]' % (CUR[gname][f'pull_{run}'][l], *CUR[gname][f'pull_{run}_ci'][l]) for l in (19, 23, 27, 31)))
json.dump(CUR, open(f'{D}/an38_curves.json', 'w'))
# per-question table
with open(f'{D}/an38_perq.csv', 'w', newline='') as fo:
    keys = ['id', 'video', 'grp', 'kind', 'task', 'g', 'role', 'gt', 'F', 'C', 'O', 'Q', 'mF', 'mC', 'mO', 'mQ', 'nC', 'nsuffix']
    w = csv.writer(fo, lineterminator='\n'); w.writerow(keys + ['lens_formed_F', 'lens_flip_F', 'att_last_log_enr_ev', 'att_last_log_enr_plc', 'rec_attn_all', 'rec_state_all', 'rec_lin_all', 'rec_O_attn_all'])
    LSd = {(x['id'], x['run']): x for x in LS}; AD = {p['id']: p for p in att_out['last']}
    for r in rows:
        rec = lambda nm: (m(r['sweep'][nm], r['gt']) - r['mF']) / (r['mC'] - r['mF']) if 'sweep' in r and abs(r['mC'] - r['mF']) > 1e-6 else ''
        a = AD.get(r['id'], {}); w.writerow([r.get(k, '') for k in keys] + [LSd[(r['id'], 'F')]['formed'], LSd[(r['id'], 'F')]['flip_layer'], a.get('log_enr_ev', ''), a.get('log_enr_plc', ''),
                                            rec('C>F attn all'), rec('C>F state all'), rec('C>F lin all'), rec('O>F attn all')])
print('wrote', D)
