"""ovo-61 analysis: results/r61/p*.jsonl + npz -> an61_summary.json, an61_perq.csv, printed tables."""
import json, glob, sys, csv, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r61'
FULL = [3, 7, 11, 15, 19, 23, 27, 31]; HEADS = [(15, 1), (15, 6), (15, 8), (15, 11), (15, 15), (19, 2), (19, 11), (19, 14)]
HI = [(FULL.index(l), h) for l, h in HEADS]; MID = [FULL.index(l) for l in (15, 19, 23)]
rows = {}
for f in sorted(glob.glob(f'{D}/p*.jsonl')) + sorted(glob.glob(f'{D}/smoke*.jsonl')):
    for l in open(f): r = json.loads(l); rows[r['id']] = r
rows = list(rows.values())
def marg(lg, gt): lg = np.array(lg); return float(lg[gt] - np.delete(lg, gt).max())
def shares(A):   # A (8, Hq, 4): 0 prefix, 1 non-evidence video, 2 evidence, 3 suffix
    M = A[MID]; return dict(heads=float(np.mean([A[a, b, 2] for a, b in HI])), evvid=float((M[:, :, 2] / (M[:, :, 1] + M[:, :, 2] + 1e-12)).mean()),
                            vid=float((M[:, :, 1] + M[:, :, 2]).mean()), suf=float(M[:, :, 3].mean()))
for r in rows:
    gt = r['gt']; r['m'] = {c: marg(v, gt) for c, v in r['cond'].items()}; r['ok'] = {c: int(np.argmax(v) == gt) for c, v in r['cond'].items()}
    r['mb'] = {c: marg(v, gt) for c, v in r['base'].items()}; r['okb'] = {c: int(np.argmax(v) == gt) for c, v in r['base'].items()}
    z = np.load(f"{D}/npz/{r['id']}.npz", allow_pickle=False); cn = list(z['cond']); am = z['am'].astype(float)
    r['sh'] = {c: shares(am[j]) for j, c in enumerate(cn)}
    bn = list(z['base']); r['shb'] = {c: shares(z['bam'].astype(float)[j]) for j, c in enumerate(bn)}
    r['role'] = 'wrong_full_right_clip' if ('own' in r['okb'] and r['ok']['none'] == 0 and r['okb']['own'] == 1) else \
                ('right_both' if (r['grp'] == 'ctl' and 'own' in r['okb'] and r['ok']['none'] == 1 and r['okb']['own'] == 1) else 'other')
G = {g: [r for r in rows if r['role'] == g] for g in ('wrong_full_right_clip', 'right_both')}
rng = np.random.default_rng(61); NB = 2000
def boot(rs, fn):
    vids = sorted({r['video'] for r in rs}); by = {v: [r for r in rs if r['video'] == v] for v in vids}; est = fn(rs); bs = []
    for _ in range(NB):
        smp = [r for v in rng.choice(vids, len(vids)) for r in by[v]]; bs.append(fn(smp))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]); return [round(float(est), 4), round(float(lo), 4), round(float(hi), 4)]
dm = lambda c, ref='none': (lambda rs: float(np.mean([r['m'][c] - r['m'][ref] for r in rs])))
acc = lambda c: (lambda rs: float(np.mean([r['ok'][c] for r in rs])))
frac = lambda c, ref='none': (lambda rs: float(np.mean([r['m'][c] - r['m'][ref] for r in rs]) / np.mean([r['mb']['own'] - r['m']['none'] for r in rs])))
OUT = dict(n_total=len(rows), n={g: [len(v), len({r['video'] for r in v})] for g, v in G.items()},
           dropped=[(r['id'], r['dropped']) for r in rows if r['dropped']], ids_diff_own=sorted({r['ids_diff'].get('own') for r in rows}, key=str),
           self_check=[[r['id'], r['cond']['self_qkv_all8'] == r['cond']['none'], r['cond']['self_kv_all8'] == r['cond']['none']] for r in rows if 'self_qkv_all8' in r['cond']])
conds = sorted({c for r in rows for c in r['cond']}); OUT['cond'] = {}
for g, rs in G.items():
    if not rs: continue
    for c in conds:
        rr = [r for r in rs if c in r['cond']]
        if not rr: continue
        e = dict(n=len(rr), acc=boot(rr, acc(c)), dmargin=boot(rr, dm(c)), margin=round(float(np.mean([r['m'][c] for r in rr])), 4),
                 right=int(sum(r['ok'][c] for r in rr)))
        if c in rr[0]['sh']:
            for k in ('heads', 'evvid', 'vid', 'suf'): e[f'share_{k}'] = round(float(np.mean([r['sh'][c][k] for r in rr])), 4)
            e['share_heads_median'] = round(float(np.median([r['sh'][c]['heads'] for r in rr])), 4)
        if g == 'wrong_full_right_clip': e['frac_gap'] = boot(rr, frac(c))
        OUT['cond'][f'{g}|{c}'] = e
    OUT[f'{g}|base'] = {b: dict(n=sum(b in r['mb'] for r in rs), acc=round(float(np.mean([r['okb'][b] for r in rs if b in r['okb']])), 4),
                               margin=round(float(np.mean([r['mb'][b] for r in rs if b in r['mb']])), 4),
                               share_evvid=round(float(np.mean([r['shb'][b]['evvid'] for r in rs if b in r['shb']])), 4)) for b in ('own', 'rand', 'other')}
    rr = [r for r in rs if all(f'qkv_{s}_all8' in r['cond'] for s in ('own', 'rand', 'other'))]
    K = {'n_all_sources': [len(rr), len({r['video'] for r in rr})]}
    for ln in ('L15_19_23', 'all8'):
        o = f'qkv_own_{ln}'
        K[ln] = {'both - kv only': boot(rr, dm(o, f'kv_own_{ln}')), 'both - query only': boot(rr, dm(o, f'q_own_{ln}')),
                 'both own - both random clip': boot(rr, dm(o, f'qkv_rand_{ln}')), 'both own - both other video': boot(rr, dm(o, f'qkv_other_{ln}')),
                 'both own - none': boot(rr, dm(o)), 'kv only - none': boot(rr, dm(f'kv_own_{ln}')), 'query only - none': boot(rr, dm(f'q_own_{ln}')),
                 'interaction (both - kv - q + none)': boot(rr, lambda s, ln=ln: float(np.mean([r['m'][f'qkv_own_{ln}'] - r['m'][f'kv_own_{ln}'] - r['m'][f'q_own_{ln}'] + r['m']['none'] for r in s])))}
        if g == 'wrong_full_right_clip':
            K[ln]['frac_gap both own'] = boot(rr, frac(o)); K[ln]['frac_gap (both own - both random)'] = boot(rr, frac(o, f'qkv_rand_{ln}'))
            K[ln]['frac_gap kv only'] = boot(rr, frac(f'kv_own_{ln}'))
            a = rr; K[ln]['four-way own both / random both right (both, own only, random only, neither)'] = [
                sum(r['ok'][o] and r['ok'][f'qkv_rand_{ln}'] for r in a), sum(r['ok'][o] and not r['ok'][f'qkv_rand_{ln}'] for r in a),
                sum((not r['ok'][o]) and r['ok'][f'qkv_rand_{ln}'] for r in a), sum((not r['ok'][o]) and not r['ok'][f'qkv_rand_{ln}'] for r in a)]
    OUT[f'{g}|contrast'] = K
    OUT[f'{g}|option_rotation_changes_answer'] = round(float(np.mean([int(np.argmax(r['cond']['none']) != np.argmax(r['cond']['none_rot'])) for r in rs])), 4)
    OUT[f'{g}|option_rotation_right'] = int(sum(r['ok']['none_rot'] for r in rs))
json.dump(OUT, open(f'{D}/an61_summary.json', 'w'), indent=1, ensure_ascii=False)
with open(f'{D}/an61_perq.csv', 'w') as fo:
    w = csv.writer(fo); w.writerow(['id', 'video', 'grp', 'role', 'gt', 'nC', 'cliplen', 'cond', 'margin', 'ok', 'share_evvid'])
    for r in rows:
        for c in r['cond']: w.writerow([r['id'], r['video'], r['grp'], r['role'], r['gt'], r['nC'], r['ks'][1] - r['ks'][0] + 1, c, round(r['m'][c], 4), r['ok'][c], r['sh'].get(c, {}).get('evvid', '')])
        for b in r['base']: w.writerow([r['id'], r['video'], r['grp'], r['role'], r['gt'], r['nC'], r['ks'][1] - r['ks'][0] + 1, 'SRC_' + b, round(r['mb'][b], 4), r['okb'][b], r['shb'][b]['evvid']])
print(json.dumps({k: v for k, v in OUT.items() if k != 'cond'}, ensure_ascii=False))
for k, v in OUT['cond'].items(): print(k, json.dumps(v))
