"""ovo-64 analysis -> an64_summary.json / an64_perq.csv."""
import json, glob, sys, csv, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r64'
rows = {}
for f in sorted(glob.glob(f'{D}/p*.jsonl')) + sorted(glob.glob(f'{D}/smoke*.jsonl')):
    for l in open(f): r = json.loads(l); rows[r['id']] = r
rows = list(rows.values())
def marg(lg, gt): lg = np.array(lg); return float(lg[gt] - np.delete(lg, gt).max())
for r in rows:
    gt = r['gt']; r['m'] = {c: marg(d['lg'], gt) for c, d in r['cond'].items()}; r['ok'] = {c: int(np.argmax(d['lg']) == gt) for c, d in r['cond'].items()}
    r['mF'] = marg(r['lgF'], gt); r['okF'] = int(np.argmax(r['lgF']) == gt)
    r['inrun'] = 'lost' if (r['ok']['a'] == 0 and r['okF'] == 1) else ('both_right' if (r['ok']['a'] == 1 and r['okF'] == 1 and r['grp'] == 'control') else 'other')
G = {g: [r for r in rows if r['inrun'] == g] for g in ('lost', 'both_right')}
rng = np.random.default_rng(64); NB = 2000
def boot(rs, fn):
    vids = sorted({r['video'] for r in rs}); by = {v: [r for r in rs if r['video'] == v] for v in vids}; est = fn(rs); bs = []
    for _ in range(NB): bs.append(fn([r for v in rng.choice(vids, len(vids)) for r in by[v]]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]); return [round(float(est), 4), round(float(lo), 4), round(float(hi), 4)]
dm = lambda c, ref='a': (lambda rs: float(np.mean([r['m'][c] - r['m'][ref] for r in rs])))
recov = lambda c, ref='a': (lambda rs: float(np.mean([r['m'][c] - r['m'][ref] for r in rs]) / np.mean([r['mF'] - r['m']['a'] for r in rs])))
OUT = dict(n_rows=len(rows), n={g: [len(v), len({r['video'] for r in v})] for g, v in G.items()},
           b0_identity=[sum(r['cond']['b0']['lg'] == r['cond']['a']['lg'] for r in rows if 'b0' in r['cond']), sum('b0' in r['cond'] for r in rows)],
           no_entries=[r['id'] for r in rows if r['ev_entries_A'] == 0], dropped=[(r['id'], r['dropped']) for r in rows if r['dropped']],
           ids_diff_own=sorted({r['ids_diff'].get('own') for r in rows}, key=str))
conds = ['a', 'b0', 'b', 'c', 'd', 'e', 'f']; OUT['cond'] = {}
for g, rs in G.items():
    OUT[f'{g}|ref'] = dict(margin_A=round(float(np.mean([r['m']['a'] for r in rs])), 4), margin_F=round(float(np.mean([r['mF'] for r in rs])), 4),
                          gap=boot(rs, lambda s: float(np.mean([r['mF'] - r['m']['a'] for r in s]))), ev_entries_median=float(np.median([r['ev_entries_A'] for r in rs])),
                          ev_tok_median=float(np.median([r['ev_tok'] for r in rs])), clean_own_right=int(sum(int(np.argmax(r['base']['own']) == r['gt']) for r in rs if 'own' in r['base'])))
    for c in conds:
        rr = [r for r in rs if c in r['cond']]
        if not rr: continue
        e = dict(n=len(rr), right=int(sum(r['ok'][c] for r in rr)), margin=round(float(np.mean([r['m'][c] for r in rr])), 4), dmargin=boot(rr, dm(c)), recovery=boot(rr, recov(c)))
        if 'm_ev' in rr[0]['cond'][c]:
            e['mass_own_evidence_entries_L15_19_23'] = round(float(np.mean([r['cond'][c]['m_ev'] for r in rr])), 5)
            e['mass_added_L15_19_23'] = round(float(np.mean([r['cond'][c]['m_add'] for r in rr])), 5)
        OUT['cond'][f'{g}|{c}'] = e
    K = {}
    rb = [r for r in rs if 'b' in r['cond']]; K['b - a'] = dict(n=len(rb), est=boot(rb, dm('b')), recovery=boot(rb, recov('b')))
    rr = [r for r in rs if all(k in r['cond'] for k in ('c', 'd', 'e', 'f'))]; K['n_cdef'] = [len(rr), len({r['video'] for r in rr})]
    for a_, b_ in (('d', 'c'), ('d', 'e'), ('d', 'f'), ('c', 'e'), ('c', 'f')):
        K[f'{a_} - {b_}'] = dict(est=boot(rr, dm(a_, b_)), recovery=boot(rr, recov(a_, b_)))
    tab = lambda a_, b_: [sum(r['ok'][a_] and r['ok'][b_] for r in rr), sum(r['ok'][a_] and not r['ok'][b_] for r in rr), sum((not r['ok'][a_]) and r['ok'][b_] for r in rr), sum((not r['ok'][a_]) and not r['ok'][b_] for r in rr)]
    K['four-way d vs c (both, d only, c only, neither)'] = tab('d', 'c'); K['four-way d vs e'] = tab('d', 'e')
    OUT[f'{g}|contrast'] = K
json.dump(OUT, open(f'{D}/an64_summary.json', 'w'), indent=1, ensure_ascii=False)
with open(f'{D}/an64_perq.csv', 'w') as fo:
    w = csv.writer(fo); w.writerow(['id', 'video', 'grp', 'inrun', 'ev_tok', 'ev_entries_A', 'cond', 'margin', 'ok'])
    for r in rows:
        for c in r['cond']: w.writerow([r['id'], r['video'], r['grp'], r['inrun'], r['ev_tok'], r['ev_entries_A'], c, round(r['m'][c], 4), r['ok'][c]])
        w.writerow([r['id'], r['video'], r['grp'], r['inrun'], r['ev_tok'], r['ev_entries_A'], 'F', round(r['mF'], 4), r['okF']])
print(json.dumps({k: v for k, v in OUT.items() if k != 'cond'}, ensure_ascii=False))
for k, v in OUT['cond'].items(): print(k, json.dumps(v))
