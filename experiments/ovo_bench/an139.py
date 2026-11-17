"""ovo-139 analysis: accuracy per method (4 cyclic option orders mean + original order), paired difference vs r0 with cluster bootstrap
(LVBench: by video; validation: by the question's source video), alpha chosen on validation only, option-position distribution, filter stats.
Prints the tables and writes results/r139/an139_out.md."""
import json, glob, os, sys, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r139'
ALPHAS = [0.25, 0.5, 1.0]; TG = lambda a: f'E{a:g}'; METH = ['r0'] + [TG(a) for a in ALPHAS]
def load(mode):
    Q, U = [], []
    for f in sorted(glob.glob(f'{R}/{mode}/*.jsonl')):
        for x in map(json.loads, open(f)): (Q if x['kind'] == 'q' else U).append(x)
    return Q, U
def corr(q, m, k): n = q['n']; return int(np.argmax(q['lg'][f'{m}@o{k}']) == (q['gt'] - k) % n)
def mean4(q, m): return np.mean([corr(q, m, k) for k in range(q['n'])])
def boot(vals, cl, seed=139, nb=5000):
    cl = np.array(cl); u = sorted(set(cl)); S = np.array([vals[cl == c].sum() for c in u]); rg = np.random.default_rng(seed)
    bs = S[rg.integers(0, len(u), (nb, len(u)))].sum(1); return S.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(u)
def summ(Q, clkey):
    out = {}; cl = [q[clkey] for q in Q]
    for m in METH:
        a4 = np.array([mean4(q, m) for q in Q]); a0 = np.array([corr(q, m, 0) for q in Q]); out[m] = dict(m4=a4.sum(), o0=a0.sum(), a4=a4, a0=a0)
    for m in METH[1:]:
        out[m]['d4'] = boot(out[m]['a4'] - out['r0']['a4'], cl); out[m]['d0'] = boot(out[m]['a0'] - out['r0']['a0'], cl)
        b = out[m]['a0'].astype(bool); r = out['r0']['a0'].astype(bool); out[m]['cells'] = (int((b & r).sum()), int((b & ~r).sum()), int((~b & r).sum()), int((~b & ~r).sum()))
    return out
def pos(Q, m):
    c = np.zeros(4, int)
    for q in Q:
        for k in range(q['n']): c[int(np.argmax(q['lg'][f'{m}@o{k}']))] += 1
    return c
L = []; P = lambda s='': (print(s), L.append(s))
Qv, Uv = load('val'); Ql, Ul = load('lvb')
P(f'# ovo-139 analysis output\n\nvalidation questions {len(Qv)} (units {len(Uv)}), LVBench questions {len(Ql)} (units {len(Ul)})')
P('\n## checks (per unit)'); 
for u in Uv + Ul: P(f"- {u['mode']} {u['unit']}: {json.dumps(u['checks'], ensure_ascii=False)} gpu={u['gpu']} job={u['job']} reads_s={u['sec_reads']} kept_share={u.get('kept_share')}")
sv = summ(Qv, 'ex') if Qv else None
if Qv:
    eq = am = tot = 0
    for u in sorted({q['unit'] for q in Qv}):
        R8 = {x['id']: x['lg'] for x in map(json.loads, open(f'{B}/results/r128/eval/val_k8/{u}.jsonl')) if x['kind'] == 'q'}
        for q in [q for q in Qv if q['unit'] == u]:
            for k in range(q['n']): a, b = q['lg'][f'r0@o{k}'], R8[q['id']][f'r0@o{k}']; eq += int(a == b); am += int(np.argmax(a) == np.argmax(b)); tot += 1
    P(f'validation r0 vs ovo-128 val_k8 r0 (cross-job): bitwise {eq}/{tot}, argmax {am}/{tot}')
if sv:
    best = max(ALPHAS, key=lambda a: (round(sv[TG(a)]['m4'], 6), -a)); P(f'\nchosen alpha on validation (4-order mean, tie -> smaller): {best}')
sl = summ(Ql, 'unit') if Ql else None
def fmt(d): return f'{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]'
P('\n## main table (counts of questions right; 4-order = mean over cyclic option orders)\n')
P('| 方法 | 验证 4 顺序平均 / %d | 差值 [95%% 区间] | LVBench 4 顺序平均 / %d | 差值 [95%% 区间] | LVBench 原顺序 | 差值 [95%% 区间] |' % (len(Qv), len(Ql)))
P('|---|---|---|---|---|---|---|')
for m in METH:
    vv = sv[m] if sv else None; ll = sl[m] if sl else None
    lab = m if m == 'r0' else f'{m}' + (' (选定)' if sv and m == TG(best) else '')
    P(f"| {lab} | {vv['m4']:.2f} | {fmt(vv['d4']) if m != 'r0' else '—'} | " + (f"{ll['m4']:.2f} | {fmt(ll['d4']) if m != 'r0' else '—'} | {ll['o0']} | {fmt(ll['d0']) if m != 'r0' else '—'} |" if ll else '— | — | — | — |'))
if sv: P(f"\nvalidation clusters (source videos): {sv['E0.25']['d4'][3]}; validation original order: " + ', '.join(f"{m} {sv[m]['o0']}" for m in METH))
if sl:
    P(f"LVBench clusters (videos): {sl['E0.25']['d4'][3]}")
    P('\n## LVBench original order: both right / only filter / only r0 / neither')
    for m in METH[1:]: P(f'- {m}: {sl[m]["cells"]}')
    P('\n## LVBench option-position distribution (picks of displayed option 1..4, all 4 orders; 314 x 4 = %d)' % (4 * len(Ql)))
    for m in METH: P(f'- {m}: {pos(Ql, m).tolist()}')
for nm, Q in (('validation', Qv), ('LVBench', Ql)):
    if not Q: continue
    P(f'\n## filter stats, {nm} (mean over questions, orders, suffix queries, heads): per store layer [dropped share of store entries, store mass before, store share after renormalisation]')
    lays = (Ul or Uv)[0]['filt_layers']
    for a in ALPHAS:
        S = np.mean(np.array([q['st'][TG(a)] for q in Q]), 0); P(f'- alpha {a}: ' + '; '.join(f'L{li} [{s[0]:.3f}, {s[1]:.3f}, {s[2]:.3f}]' for li, s in zip(lays, S)))
open(f'{R}/an139_out.md', 'w').write('\n'.join(L) + '\n')
