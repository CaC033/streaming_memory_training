"""ovo-60 analysis: results/r60/p*.jsonl + npz -> summary tables (printed + an60_summary.json + an60_perq.csv)."""
import json, glob, sys, os, csv, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r60'
FULL = [3, 7, 11, 15, 19, 23, 27, 31]; HEADS = [(15, 1), (15, 6), (15, 8), (15, 11), (15, 15), (19, 2), (19, 11), (19, 14)]
HI = [(FULL.index(l), h) for l, h in HEADS]; MID = [FULL.index(l) for l in (15, 19, 23)]
rows = {}
for f in sorted(glob.glob(f'{D}/p*.jsonl')) + sorted(glob.glob(f'{D}/smoke*.jsonl')):
    for l in open(f): r = json.loads(l); rows[r['id']] = r
rows = list(rows.values())
def marg(lg, gt): lg = np.array(lg); o = np.delete(lg, gt); return float(lg[gt] - o.max())
for r in rows:
    gt = r['gt']; r['m'] = {c: marg(v, gt) for c, v in r['cond'].items()}; r['ok'] = {c: int(np.argmax(v) == gt) for c, v in r['cond'].items()}
    r['mb'] = {c: marg(v, gt) for c, v in r['base'].items()}; r['okb'] = {c: int(np.argmax(v) == gt) for c, v in r['base'].items()}
    z = np.load(f"{D}/npz/{r['id']}.npz"); cn = list(z['cond']); am = z['am'].astype(float); al = z['al'].astype(float)
    r['sh'] = {c: dict(heads=float(np.mean([am[j, a, b, 2] for a, b in HI])), mid=float(am[j][MID, :, 2].mean()), all8=float(am[j][:, :, 2].mean()),
                       last_heads=float(np.mean([al[j, a, b, 2] for a, b in HI])), last_mid=float(al[j][MID, :, 2].mean())) for j, c in enumerate(cn)}
    bn = list(z['base']); bam = z['bam'].astype(float)
    r['shb'] = {c: dict(heads=float(np.mean([bam[j, a, b, 2] for a, b in HI])), mid=float(bam[j][MID, :, 2].mean())) for j, c in enumerate(bn)}
    r['role'] = 'D1run' if (r['ok']['none'] == 0 and r['okb']['own'] == 1) else ('ctlrun' if (r['grp'] == 'ctl' and r['ok']['none'] == 1 and r['okb']['own'] == 1) else 'other')
G = {'D1run': [r for r in rows if r['role'] == 'D1run'], 'ctlrun': [r for r in rows if r['role'] == 'ctlrun']}
rng = np.random.default_rng(60); NB = 2000
def boot(rs, fn):
    vids = sorted({r['video'] for r in rs}); by = {v: [r for r in rs if r['video'] == v] for v in vids}; est = fn(rs); bs = []
    for _ in range(NB):
        smp = [r for v in rng.choice(vids, len(vids)) for r in by[v]]
        try: bs.append(fn(smp))
        except ZeroDivisionError: pass
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]); return [round(est, 4), round(float(lo), 4), round(float(hi), 4)]
def dm(c, ref='none'): return lambda rs: float(np.mean([r['m'][c] - r['m'][ref] for r in rs]))
def acc(c): return lambda rs: float(np.mean([r['ok'][c] for r in rs]))
def rec(c): return lambda rs: float(np.mean([r['m'][c] - r['m']['none'] for r in rs]) / np.mean([r['mb']['own'] - r['m']['none'] for r in rs]))
def flip(c, to_right=True): return lambda rs: float(np.mean([(r['ok'][c] == 1) if to_right else (r['ok'][c] == 0) for r in rs]))
OUT = {'n': {g: [len(v), len({r['video'] for r in v})] for g, v in G.items()}, 'n_total': len(rows), 'groups_qsel': {}}
for g in ('D1', 'ctl'): OUT['groups_qsel'][g] = sum(r['grp'] == g for r in rows)
conds = sorted({c for r in rows for c in r['cond']})
OUT['cond'] = {}
for g, rs in G.items():
    if not rs: continue
    for c in conds:
        rr = [r for r in rs if c in r['cond']]
        if not rr: continue
        e = dict(n=len(rr), acc=boot(rr, acc(c)), dmargin=boot(rr, dm(c)), margin=round(float(np.mean([r['m'][c] for r in rr])), 4))
        if c in rr[0]['sh']: e['share_heads_median'] = round(float(np.median([r['sh'][c]['heads'] for r in rr])), 4); e['share_mid_mean'] = round(float(np.mean([r['sh'][c]['mid'] for r in rr])), 4)
        if g == 'D1run': e['recovery'] = boot(rr, rec(c))
        OUT['cond'][f'{g}|{c}'] = e
    OUT[f'{g}|base'] = {b: dict(acc=round(float(np.mean([r['okb'][b] for r in rs if b in r['okb']])), 4), margin=round(float(np.mean([r['mb'][b] for r in rs if b in r['mb']])), 4),
                               share_heads_median=round(float(np.median([r['shb'][b]['heads'] for r in rs if b in r['shb']])), 4)) for b in ('own', 'rand', 'other')}
    # key contrasts on questions with all three sources
    rr = [r for r in rs if 'rand_all8_all' in r['cond']]
    K = {}
    for ln in ('L15_19_23', 'all8', 'L15', 'L23'):
        for sc in (['all', 'qo', 'tail'] if ln == 'all8' else ['all']):
            co, cr, cx = f'own_{ln}_{sc}', f'rand_{ln}_{sc}', f'other_{ln}_{sc}'
            if co not in rr[0]['cond']: continue
            K[f'{ln}_{sc}'] = dict(n=len(rr), own_minus_rand=boot(rr, dm(co, cr)), own_minus_other=boot(rr, dm(co, cx)), own_minus_none=boot(rr, dm(co)))
    K['all8_all_gate'] = dict(own_minus_rand=boot(rr, dm('own_all8_all_gate', 'rand_all8_all_gate')), own_minus_none=boot(rr, dm('own_all8_all_gate')))
    OUT[f'{g}|contrast'] = K
    OUT[f'{g}|randflip_rot'] = round(float(np.mean([int(np.argmax(r['cond']['none']) != np.argmax(r['cond']['none_rot'])) for r in rs])), 4)
    OUT[f'{g}|n_no_rand'] = sum('rand_all8_all' not in r['cond'] for r in rs)
# random flip rate pooled (both groups): answer change under cyclic option rotation of the full-KV pass
allr = G['D1run'] + G['ctlrun']
OUT['randflip_rot_pooled'] = boot(allr, lambda rs: float(np.mean([int(np.argmax(r['cond']['none']) != np.argmax(r['cond']['none_rot'])) for r in rs])))
# four-cell tables for D1run: own_all8_all vs none (right/wrong) and rand / other
OUT['D1run|fixed'] = {c: [int(sum(r['ok'].get(c, 0) for r in G['D1run'])), len(G['D1run'])] for c in conds}
OUT['ctlrun|broken'] = {c: [int(sum(1 - r['ok'].get(c, 1) for r in G['ctlrun'])), len(G['ctlrun'])] for c in conds}
OUT['self_check'] = [r['cond']['self_all8_all'] == r['cond']['none'] for r in rows if 'self_all8_all' in r['cond']]
OUT['self_check_maxdiff'] = max([float(np.abs(np.array(r['cond']['self_all8_all']) - np.array(r['cond']['none'])).max()) for r in rows if 'self_all8_all' in r['cond']] or [0])
json.dump(OUT, open(f'{D}/an60_summary.json', 'w'), indent=1, ensure_ascii=False)
with open(f'{D}/an60_perq.csv', 'w') as fo:
    w = csv.writer(fo); w.writerow(['id', 'video', 'grp', 'role', 'gt', 'nC', 'cliplen', 'cond', 'margin', 'ok', 'share_heads', 'share_mid'])
    for r in rows:
        for c in r['cond']:
            s = r['sh'].get(c, {}); w.writerow([r['id'], r['video'], r['grp'], r['role'], r['gt'], r['nC'], r['ks'][1] - r['ks'][0] + 1, c, round(r['m'][c], 4), r['ok'][c], s.get('heads', ''), s.get('mid', '')])
        for b in r['base']: w.writerow([r['id'], r['video'], r['grp'], r['role'], r['gt'], r['nC'], r['ks'][1] - r['ks'][0] + 1, 'SRC_' + b, round(r['mb'][b], 4), r['okb'][b], r['shb'][b]['heads'], r['shb'][b]['mid']])
print(json.dumps({k: v for k, v in OUT.items() if k != 'cond'}, ensure_ascii=False))
for k, v in OUT['cond'].items(): print(k, json.dumps(v))
