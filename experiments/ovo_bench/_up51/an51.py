"""ovo-51 analysis. usage: python an51.py <rows.jsonl ...> --ref ref51.json --qmeta meta.jsonl --out prefix"""
import sys, json, re, argparse, numpy as np, csv
ap = argparse.ArgumentParser(); ap.add_argument('rows', nargs='+'); ap.add_argument('--ref'); ap.add_argument('--meta'); ap.add_argument('--out', default='an51')
a = ap.parse_args()
FULL = [3, 7, 11, 15, 19, 23, 27, 31]; HEADS = [(15, 1), (15, 6), (15, 8), (15, 11), (15, 15), (19, 2), (19, 11), (19, 14)]
rows = {}
for f in a.rows:
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        rows.setdefault(r['id'], r)
rows = list(rows.values()); ref = json.load(open(a.ref)) if a.ref else None
meta = {json.loads(l)['id']: json.loads(l) for l in open(a.meta)} if a.meta else {}
clk = re.compile(r'\b\d{1,2}:\d{2}\b')
def m(lg, gt): lg = np.asarray(lg, float); return float(lg[gt] - np.max(np.delete(lg, gt)))
def mL(L, gt): L = np.asarray(L, float); return L[:, gt] - np.max(np.delete(L, gt, 1), 1)
def ok(lg, gt): return int(np.argmax(lg) == gt)
def evsh(ms):   # ms: (8,16) mass on a segment set -> evidence-head share, layer 15/19/23 all-head share
    M_ = np.asarray(ms); return float(np.mean([M_[FULL.index(l), h] for l, h in HEADS])), [float(M_[FULL.index(l)].mean()) for l in (15, 19, 23)]
P = []
for r in rows:
    gt = r['gt']; r['mA'] = m(r['lgA'], gt); r['mF'] = m(r['lgF'], gt); r['okA'] = ok(r['lgA'], gt); r['okF'] = ok(r['lgF'], gt)
    lq = mL(r['lensQ'], gt); r['pushA'] = (mL(r['lensA'], gt) - lq)[[15, 19, 23]].tolist(); r['pushF'] = (mL(r['lensF'], gt) - lq)[[15, 19, 23]].tolist(); r['lq'] = lq
    r['shA'] = evsh(r['massA']['ev']); r['shF'] = evsh(r['massF']['ev'])
    r['role'] = ('lost' if (not r['okA'] and r['okF']) else 'other_lostcand') if r['grp'] in ('lost', 'lost_wide') else ('control' if (r['okA'] and r['okF']) else 'other_control')
    r['clock'] = bool(clk.search(meta.get(r['id'], {}).get('q', ''))) if meta else None
def boot_ratio(num, den, vids, B=2000, seed=0):
    num, den, vids = np.asarray(num, float), np.asarray(den, float), np.asarray(vids); u = np.unique(vids); ix = {v: np.where(vids == v)[0] for v in u}; rg = np.random.default_rng(seed); out = []
    for _ in range(B):
        s = np.concatenate([ix[v] for v in rg.choice(u, len(u))]); out.append(num[s].mean() / den[s].mean())
    return float(num.mean() / den.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
def boot_mean(x, vids, B=2000, seed=0):
    x, vids = np.asarray(x, float), np.asarray(vids); u = np.unique(vids); ix = {v: np.where(vids == v)[0] for v in u}; rg = np.random.default_rng(seed)
    out = [x[np.concatenate([ix[v] for v in rg.choice(u, len(u))])].mean() for _ in range(B)]
    return float(x.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
def boot_rdiff(n1, n2, den, vids, B=2000, seed=0):   # (mean n1 - mean n2) / mean den, same resample
    n1, n2, den, vids = map(np.asarray, (n1, n2, den, vids)); u = np.unique(vids); ix = {v: np.where(vids == v)[0] for v in u}; rg = np.random.default_rng(seed); out = []
    for _ in range(B):
        s = np.concatenate([ix[v] for v in rg.choice(u, len(u))]); out.append((n1[s].mean() - n2[s].mean()) / den[s].mean())
    return float((n1.mean() - n2.mean()) / den.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
F3 = lambda t: '%+.2f [%+.2f, %+.2f]' % t
out = {}
print('rows', len(rows), {k: sum(r['role'] == k for r in rows) for k in ('lost', 'other_lostcand', 'control', 'other_control')})
if ref:
    for key, f in (('A', 'lgA'), ('F', 'lgF')):
        both = [r for r in rows if str(r['id']) in ref[key]]
        ag = np.mean([np.argmax(r[f]) == np.argmax(ref[key][str(r['id'])]) for r in both]); dm = np.median([np.max(np.abs(np.array(r[f]) - np.array(ref[key][str(r['id'])]))) for r in both])
        out[f'repro_{key}'] = (len(both), float(ag), float(dm)); print(f'reproduction {key}: n {len(both)} agreement {ag:.3f} median max|dlogit| {dm:.3f}')
conds = sorted({c for r in rows for c in r['conds']})
def mx(r, c): return m(r['conds'][c]['lg'], r['gt']) if c in r['conds'] else np.nan
def table(G, name):
    vids = [r['video'] for r in G]; den = [r['mF'] - r['mA'] for r in G]; res = {}
    for c in conds:
        H = [r for r in G if c in r['conds']]
        if not H: continue
        num = [mx(r, c) - r['mA'] for r in H]; d = [r['mF'] - r['mA'] for r in H]; v = [r['video'] for r in H]
        rec = boot_ratio(num, d, v) if name == 'lost' else None
        dm = boot_mean(num, v); flips = sum(ok(r['conds'][c]['lg'], r['gt']) != r['okA'] for r in H)
        fix = sum(ok(r['conds'][c]['lg'], r['gt']) and not r['okA'] for r in H); brk = sum((not ok(r['conds'][c]['lg'], r['gt'])) and r['okA'] for r in H)
        res[c] = dict(n=len(H), rec=rec, dmargin=dm, fixed=fix, broken=brk)
    return res
L = [r for r in rows if r['role'] == 'lost']; C = [r for r in rows if r['role'] == 'control']
TL = table(L, 'lost'); TC = table(C, 'control'); out['TL'] = TL; out['TC'] = TC
gapL = boot_mean([r['mF'] - r['mA'] for r in L], [r['video'] for r in L]); print('lost in-run', len(L), 'videos', len({r['video'] for r in L}), 'gap F-A margin', F3(gapL))
print('%-28s %-26s %-6s | %-22s %s' % ('condition', 'lost: recovery', 'fixed', 'control: margin change', 'broken'))
for c in conds:
    if c in TL:
        t = TL[c]; tc = TC.get(c)
        print('%-28s %-26s %2d/%-3d | %-22s %s' % (c, F3(t['rec']), t['fixed'], t['n'], F3(tc['dmargin']) if tc else '-', f"{tc['broken']}/{tc['n']}" if tc else '-'))
def cmp(G, c1, c2s, label):
    H = [r for r in G if c1 in r['conds'] and all(c in r['conds'] for c in c2s)]
    if len(H) < 2: return None
    n1 = [mx(r, c1) for r in H]; n2 = [np.mean([mx(r, c) for c in c2s]) for r in H]; d = [r['mF'] - r['mA'] for r in H]
    t = boot_rdiff(n1, n2, d, [r['video'] for r in H]); print(f'  {label}: {F3(t)} (n {len(H)})'); return t
print('pre-registered comparisons (recovery differences, lost in-run):')
CMP = {}
CMP['H1 add F ev - add F rand'] = cmp(L, 'add F ev', ['add F rand0', 'add F rand1'], 'H1 add F evidence - add F random')
CMP['H1a add F ev vis - rand vis'] = cmp(L, 'add F ev vis', ['add F rand0 vis', 'add F rand1 vis'], 'H1a add F evidence visual - random visual')
CMP['H1b add F ev txt - rand txt'] = cmp(L, 'add F ev txt', ['add F rand0 txt', 'add F rand1 txt'], 'H1b add F evidence time text - random time text')
CMP['H2 add A ev - add A rand'] = cmp(L, 'add A ev', ['add A rand0', 'add A rand1'], 'H2 add A-own evidence - A-own random')
CMP['H2 add F ev - add A ev'] = cmp(L, 'add F ev', ['add A ev'], 'H2 add F evidence - add A-own evidence')
CMP['H2 add F ev vis - add A ev vis'] = cmp(L, 'add F ev vis', ['add A ev vis'], 'H2 visual only: F - A-own')
CMP['H3 F state - O state'] = cmp(L, 'F>A state all', ['O>A state all'], 'H3 F state - other-video state')
CMP['attn F - O'] = cmp(L, 'F>A attn all', ['O>A attn all'], 'attention outputs F - other video')
out['CMP'] = CMP
# clock split
for lab, G in (('clock', [r for r in L if r['clock']]), ('non-clock', [r for r in L if r['clock'] is False])):
    if len(G) < 3: continue
    print(f'-- {lab} lost n={len(G)}')
    for c in ('add F ev', 'add F ev vis', 'add F ev txt', 'add F rand0', 'add A ev', 'F>A state all', 'Asel Fcontent', 'F>A attn all'):
        H = [r for r in G if c in r['conds']]
        if H: print('   %-16s recovery %s fixed %d/%d' % (c, F3(boot_ratio([mx(r, c) - r['mA'] for r in H], [r['mF'] - r['mA'] for r in H], [r['video'] for r in H])), sum(ok(r['conds'][c]['lg'], r['gt']) for r in H), len(H)))
    for c1, c2 in (('add F ev vis', ['add F rand0 vis', 'add F rand1 vis']), ('add F ev txt', ['add F rand0 txt', 'add F rand1 txt'])): cmp(G, c1, c2, f'{lab}: {c1} - random')
# mechanism readouts
def desc(G, f, label):
    t = boot_mean([f(r) for r in G], [r['video'] for r in G]); return t
print('-- readouts (mean [95%]); lost vs control')
RD = {}
for lab, f in (('A ev share (8 ev heads)', lambda r: r['shA'][0]), ('F ev share (8 ev heads)', lambda r: r['shF'][0]),
               ('A ev share L23', lambda r: r['shA'][1][2]), ('F ev share L23', lambda r: r['shF'][1][2]),
               ('A push L15', lambda r: r['pushA'][0]), ('A push L19', lambda r: r['pushA'][1]), ('A push L23', lambda r: r['pushA'][2]),
               ('F push L15', lambda r: r['pushF'][0]), ('F push L19', lambda r: r['pushF'][1]), ('F push L23', lambda r: r['pushF'][2]),
               ('A ev entries / F ev tokens', lambda r: r['ev_entries_A'] / max(1, r['ev_tok_F'])), ('A ev members / F ev tokens', lambda r: r['ev_members_A'] / max(1, r['ev_tok_F'])),
               ('A ev entries', lambda r: r['ev_entries_A'])):
    tl = desc(L, f, lab); tc = desc(C, f, lab) if C else None; RD[lab] = (tl, tc); print('   %-30s lost %s | control %s' % (lab, F3(tl), F3(tc) if tc else '-'))
for c in ('add F ev', 'add F ev vis', 'add A ev', 'add F rand0', 'Asel Fcontent'):
    for G, lab in ((L, 'lost'), (C, 'control')):
        H = [r for r in G if c in r['conds'] and 'mass' in r['conds'][c]]
        if not H: continue
        sh = boot_mean([evsh(r['conds'][c]['mass']['ev'])[0] for r in H], [r['video'] for r in H])
        pu = boot_mean([float(mL(r['conds'][c]['lens'], r['gt'])[2] - r['lq'][23]) for r in H], [r['video'] for r in H])
        RD[f'{c} {lab}'] = (sh, pu); print('   %-14s %-8s ev share %s  push L23 %s' % (c, lab, F3(sh), F3(pu)))
out['RD'] = RD
with open(a.out + '_perq.csv', 'w') as fo:
    w = csv.writer(fo); cs = conds
    w.writerow(['id', 'video', 'grp', 'role', 'task', 'clock', 'gt', 'evk0', 'evk1', 'ev_tok_F', 'ev_entries_A', 'ev_members_A', 'mA', 'mF', 'shA', 'shF', 'pushA23', 'pushF23'] + [f'm {c}' for c in cs])
    for r in rows: w.writerow([r['id'], r['video'], r['grp'], r['role'], r['task'], r['clock'], r['gt'], r['evk'][0], r['evk'][1], r['ev_tok_F'], r['ev_entries_A'], r['ev_members_A'], round(r['mA'], 3), round(r['mF'], 3), round(r['shA'][0], 4), round(r['shF'][0], 4), round(r['pushA'][2], 3), round(r['pushF'][2], 3)] + [round(mx(r, c), 3) for c in cs])
json.dump(out, open(a.out + '_summary.json', 'w'), indent=1, default=str)
