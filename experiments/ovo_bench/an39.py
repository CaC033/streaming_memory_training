"""ovo-39 analysis: python an39.py results/r39 -> an39_table.csv, an39_perq.csv, printed summary"""
import sys, os, json, glob, numpy as np, csv
D = sys.argv[1]; PAT = sys.argv[2] if len(sys.argv) > 2 else 'mask_p*.jsonl'; FULL = [3, 7, 11, 15, 19, 23, 27, 31]
HEADS = [(15, 1), (15, 6), (15, 8), (15, 11), (15, 15), (19, 2), (19, 11), (19, 14)]   # ovo-38 evidence heads (mean over question tokens)
HI = [(FULL.index(l), h) for l, h in HEADS]; K = [8, 32, 128, 512]
rows = {}
for f in sorted(glob.glob(f'{D}/{PAT}')):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        rows.setdefault(r['id'], r)
rows = list(rows.values()); print('questions', len(rows), {g: sum(r['role'] == g for r in rows) for g in ('inrun_D1', 'control')})
m = lambda lg, gt: float(np.asarray(lg)[gt] - np.max(np.delete(np.asarray(lg), gt)))
mL = lambda L, gt: float(np.asarray(L)[gt] - np.max(np.delete(np.asarray(L), gt)))
dev = []
for r in rows:
    z = np.load(f'{D}/npz/{r["id"]}_mask.npz'); names = list(z['names']); ev = z['ev_mean']
    sh = {n: float(np.mean([ev[j][a, b] for a, b in HI])) for j, n in enumerate(names)}
    gt = r['gt']; r['mF'] = m(r['lgF'], gt); r['mC'] = m(r['lgC38'], gt); r['shF'] = sh['base']; r['pushF'] = mL(r['lensF'][23], gt) - mL(r['lensQ'][23], gt)
    dev.append(abs(np.max(np.abs(np.array(r['lgF']) - np.array(r['lgF38'])))))
    r['c'] = {}
    for n, d in r['conds'].items():
        r['c'][n] = dict(m=m(d['lg'], gt), ok=int(np.argmax(d['lg']) == gt), sh=sh[n], push=mL(d['lens23'], gt) - mL(r['lensQ'][23], gt), rm=d['removed_rank_mass'])
print('base full-KV logits vs ovo-38: max |diff| %.3f; same prediction %d/%d' % (max(dev), sum(int(np.argmax(r['lgF']) == np.argmax(r['lgF38'])) for r in rows), len(rows)))
def cond(r, kind, k):
    if kind == 'random':
        xs = [r['c'][f'random {k} #{d}'] for d in (0, 1) if f'random {k} #{d}' in r['c']]
        return {key: float(np.mean([x[key] for x in xs])) for key in xs[0]} if xs else None
    return r['c'].get(f'{kind} {k}')
def boot(vals, vids, B=2000, ratio_den=None):
    vals = np.asarray(vals, float); vids = np.asarray(vids); u = np.unique(vids); ix = {v: np.where(vids == v)[0] for v in u}; rg = np.random.default_rng(0); out = []
    den = None if ratio_den is None else np.asarray(ratio_den, float)
    for _ in range(B):
        s = np.concatenate([ix[v] for v in rg.choice(u, len(u))]); out.append(vals[s].mean() / den[s].mean() if den is not None else vals[s].mean())
    est = vals.mean() / den.mean() if den is not None else vals.mean()
    return float(est), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
F3 = lambda t: '%.2f [%.2f, %.2f]' % t
TAB = []
for grp in ('inrun_D1', 'control'):
    G = [r for r in rows if r['role'] == grp]; vids = [r['video'] for r in G]
    print(f'\n== {grp}: n={len(G)}, videos={len(set(vids))}; base accuracy {np.mean([int(np.argmax(r["lgF"]) == r["gt"]) for r in G]):.2f}; '
          f'evidence share {np.mean([r["shF"] for r in G]):.3f}; layer-23 push {np.mean([r["pushF"] for r in G]):.2f}')
    for k in K:
        for kind in ('top', 'random', 'adjacent'):
            H = [(r, cond(r, kind, k)) for r in G if cond(r, kind, k) is not None]
            if not H: continue
            v_ = [r['video'] for r, _ in H]
            dm = boot([c['m'] - r['mF'] for r, c in H], v_); acc = np.mean([c['ok'] for _, c in H]); dsh = boot([c['sh'] - r['shF'] for r, c in H], v_)
            dpu = boot([c['push'] - r['pushF'] for r, c in H], v_)
            rec = boot([c['m'] - r['mF'] for r, c in H], v_, ratio_den=[r['mC'] - r['mF'] for r, _ in H]) if grp == 'inrun_D1' else (float('nan'),) * 3
            rmm = np.mean([c['rm'] for _, c in H])
            TAB.append(dict(group=grp, k=k, removal=kind, n=len(H), d_margin=dm[0], d_margin_lo=dm[1], d_margin_hi=dm[2], recovery=rec[0], rec_lo=rec[1], rec_hi=rec[2],
                            accuracy=acc, d_share=dsh[0], d_share_lo=dsh[1], d_share_hi=dsh[2], d_push23=dpu[0], d_push23_lo=dpu[1], d_push23_hi=dpu[2], removed_attention=rmm))
            print(f'  k={k:3d} {kind:8s} n={len(H):2d} margin change {F3(dm)}  recovery {F3(rec)}  accuracy {acc:.2f}  share change {F3(dsh)}  push23 change {F3(dpu)}  removed attention {rmm:.3f}')
        # top minus random (paired)
        H = [(r, cond(r, 'top', k), cond(r, 'random', k)) for r in G if cond(r, 'top', k) is not None and cond(r, 'random', k) is not None]
        if H:
            v_ = [r['video'] for r, _, _ in H]
            d1 = boot([t['m'] - q['m'] for _, t, q in H], v_); d2 = boot([t['sh'] - q['sh'] for _, t, q in H], v_); d3 = boot([t['ok'] - q['ok'] for _, t, q in H], v_)
            TAB.append(dict(group=grp, k=k, removal='top minus random', n=len(H), d_margin=d1[0], d_margin_lo=d1[1], d_margin_hi=d1[2], d_share=d2[0], d_share_lo=d2[1], d_share_hi=d2[2], accuracy=d3[0]))
            print(f'  k={k:3d} TOP MINUS RANDOM: margin {F3(d1)}  share {F3(d2)}  accuracy {F3(d3)}')
with open(f'{D}/an39_table.csv', 'w', newline='') as fo:
    keys = sorted({k for t in TAB for k in t}, key=lambda s: list(TAB[0]).index(s) if s in TAB[0] else 99)
    w = csv.DictWriter(fo, fieldnames=keys, lineterminator='\n'); w.writeheader(); [w.writerow(t) for t in TAB]
with open(f'{D}/an39_perq.csv', 'w', newline='') as fo:
    w = csv.writer(fo, lineterminator='\n'); cols = [f'{kind} {k}' for k in K for kind in ('top', 'random', 'adjacent')]
    w.writerow(['id', 'video', 'role', 'task', 'gt', 'nC', 'ev_chunks', 'mF', 'mC', 'shareF', 'push23F'] + [f'margin {c}' for c in cols] + [f'share {c}' for c in cols])
    for r in rows:
        cs = [cond(r, c.split()[0], int(c.split()[1])) for c in cols]
        w.writerow([r['id'], r['video'], r['role'], r['task'], r['gt'], r['nC'], r['evk'][1] - r['evk'][0] + 1, round(r['mF'], 4), round(r['mC'], 4), round(r['shF'], 5), round(r['pushF'], 4)] +
                   [round(x['m'], 4) if x else '' for x in cs] + [round(x['sh'], 5) if x else '' for x in cs])
print('wrote', D)
