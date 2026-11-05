"""ovo-63 analysis -> an63_summary.json / an63_perq.csv / printed tables."""
import json, glob, sys, csv, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r63'
FULL = [3, 7, 11, 15, 19, 23, 27, 31]; HEADS = [(15, 1), (15, 6), (15, 8), (15, 11), (15, 15), (19, 2), (19, 11), (19, 14)]
HI = [(FULL.index(l), h) for l, h in HEADS]; MID = [FULL.index(l) for l in (15, 19, 23)]
rows = {}
for f in sorted(glob.glob(f'{D}/p*.jsonl')) + sorted(glob.glob(f'{D}/smoke*.jsonl')):
    for l in open(f): r = json.loads(l); rows[r['id']] = r
skipped = [(r['id'], r['role'], r['skipped']) for r in rows.values() if 'skipped' in r]
rows = [r for r in rows.values() if 'skipped' not in r]
def marg(lg, gt): lg = np.array(lg); return float(lg[gt] - np.delete(lg, gt).max())
for r in rows:
    if 'none_rot' in r['cond']: r['cond']['none_rot'] = list(np.roll(np.array(r['cond']['none_rot']), 1))   # mq63 stored the rotated-order scores; shown j = original (j+1)%4
    gt = r['gt']; r['m'] = {c: marg(v, gt) for c, v in r['cond'].items()}; r['ok'] = {c: int(np.argmax(v) == gt) for c, v in r['cond'].items()}
    r['mb'] = {c: marg(v, gt) for c, v in r['base'].items()}; r['okb'] = {c: int(np.argmax(v) == gt) for c, v in r['base'].items()}
    z = np.load(f"{D}/npz/{r['id']}.npz"); cn = list(z['cond']); am = z['am'].astype(float)
    r['sh'] = {}
    for j, c in enumerate(cn):
        M = am[j][MID]; r['sh'][c] = dict(evvid=float((M[:, :, 2] / (M[:, :, 1] + M[:, :, 2] + 1e-12)).mean()), heads=float(np.mean([am[j, a, b, 2] for a, b in HI])))
    r['inrun'] = 'wrong_full_right_clip' if (r['ok']['none'] == 0 and r['okb'].get('own') == 1) else ('right_both' if (r['grp'] == 'ctl' and r['ok']['none'] == 1 and r['okb'].get('own') == 1) else 'other')
G = {g: [r for r in rows if r['inrun'] == g] for g in ('wrong_full_right_clip', 'right_both')}
rng = np.random.default_rng(63); NB = 2000
def boot(rs, fn):
    vids = sorted({r['video'] for r in rs}); by = {v: [r for r in rs if r['video'] == v] for v in vids}; est = fn(rs); bs = []
    for _ in range(NB): bs.append(fn([r for v in rng.choice(vids, len(vids)) for r in by[v]]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]); return [round(float(est), 4), round(float(lo), 4), round(float(hi), 4)]
dm = lambda c, ref='none': (lambda rs: float(np.mean([r['m'][c] - r['m'][ref] for r in rs])))
frac = lambda c, ref='none': (lambda rs: float(np.mean([r['m'][c] - r['m'][ref] for r in rs]) / np.mean([r['mb']['own'] - r['m']['none'] for r in rs])))
OUT = dict(n_rows=len(rows), skipped=skipped, n={g: [len(v), len({r['video'] for r in v})] for g, v in G.items()},
           role_vs_inrun={f'{a}->{b}': sum(r['role'] == a and r['inrun'] == b for r in rows) for a in ('wrong_full_right_clip', 'right_both') for b in ('wrong_full_right_clip', 'right_both', 'other')},
           self_check=[[r['id'], r['cond']['self_rerun'] == r['cond']['none']] for r in rows if 'self_rerun' in r['cond']],
           dropped=[(r['id'], r['dropped']) for r in rows if r['dropped']])
conds = sorted({c for r in rows for c in r['cond']}); OUT['cond'] = {}
for g, rs in G.items():
    for c in conds:
        rr = [r for r in rs if c in r['cond']]
        if not rr: continue
        e = dict(n=len(rr), right=int(sum(r['ok'][c] for r in rr)), margin=round(float(np.mean([r['m'][c] for r in rr])), 4), dmargin=boot(rr, dm(c)))
        if g == 'wrong_full_right_clip': e['frac_gap'] = boot(rr, frac(c))
        if c in rr[0]['sh']: e['share_evvid'] = round(float(np.mean([r['sh'][c]['evvid'] for r in rr])), 4); e['share_heads_median'] = round(float(np.median([r['sh'][c]['heads'] for r in rr])), 4)
        OUT['cond'][f'{g}|{c}'] = e
    OUT[f'{g}|base'] = {b: dict(n=sum(b in r['mb'] for r in rs), right=int(sum(r['okb'].get(b, 0) for r in rs)), margin=round(float(np.mean([r['mb'][b] for r in rs if b in r['mb']])), 4)) for b in ('own', 'rand', 'other')}
    rr = [r for r in rs if 'rand_res8' in r['cond'] and 'other_res8' in r['cond']]; K = {'n_all_sources': [len(rr), len({r['video'] for r in rr})]}
    for L in (8, 16, 24):
        K[f'L{L}'] = {'own - random': boot(rr, dm(f'own_res{L}', f'rand_res{L}')), 'own - other video': boot(rr, dm(f'own_res{L}', f'other_res{L}'))}
        if g == 'wrong_full_right_clip': K[f'L{L}']['frac (own - random)'] = boot(rr, frac(f'own_res{L}', f'rand_res{L}'))
    for L in (8, 16, 24, 32):
        K[f'comp L{L}'] = {'attn - lin': boot(rs, dm(f'own_attn{L}', f'own_lin{L}'))}
        if f'own_res{L}' in rs[0]['cond']: K[f'comp L{L}']['res - attn'] = boot(rs, dm(f'own_res{L}', f'own_attn{L}')); K[f'comp L{L}']['res - lin'] = boot(rs, dm(f'own_res{L}', f'own_lin{L}'))
    for L1, L2 in ((4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28)):
        K[f'step res {L1}->{L2}'] = boot(rs, dm(f'own_res{L1}', f'own_res{L2}'))
    OUT[f'{g}|contrast'] = K
    OUT[f'{g}|option_rotation_right'] = int(sum(r['ok']['none_rot'] for r in rs))
json.dump(OUT, open(f'{D}/an63_summary.json', 'w'), indent=1, ensure_ascii=False)
with open(f'{D}/an63_perq.csv', 'w') as fo:
    w = csv.writer(fo); w.writerow(['id', 'video', 'grp', 'role61', 'inrun', 'ntok_window', 'cond', 'margin', 'ok', 'share_evvid'])
    for r in rows:
        for c in r['cond']: w.writerow([r['id'], r['video'], r['grp'], r['role'], r['inrun'], r['ntok_window'], c, round(r['m'][c], 4), r['ok'][c], r['sh'].get(c, {}).get('evvid', '')])
        for b in r['base']: w.writerow([r['id'], r['video'], r['grp'], r['role'], r['inrun'], r['ntok_window'], 'SRC_' + b, round(r['mb'][b], 4), r['okb'][b], ''])
print(json.dumps({k: v for k, v in OUT.items() if k not in ('cond', 'self_check')}, ensure_ascii=False)); print('self_check all equal', all(x[1] for x in OUT['self_check']), len(OUT['self_check']))
for k, v in OUT['cond'].items(): print(k, json.dumps(v))
