"""ovo-172 / T017 analysis (CPU, offline diagnostic): salience-weighted votes and two score corrections, replayed on the T009 videos.
Reads results/r172/<video>.npz (m172.py: U, DROP, SAL, UW_*), results/r166/<video>.npz (m166.py: A by age, for a_young) and
results/r170/<video>.qatt.npz + .jsonl (m170.py: question attention per token on the full cache). Rules: tasks/T017_scoring_variants_replay.md
section 4, written 2026-12-13 before any run. Replay, candidate set, attention kept and read tokens kept as an170.py (replay_end and
spread copied unchanged); evidence seconds kept >= 1 as an169.py (seconds clipped to the stream, seconds still in the recent window left out). Step 0 cell
average is over the whole video (offline position baseline, not causal; the causal one is e_cell).
Per video = mean over units (store layer, KV head) and questions; mean over videos; video-level bootstrap.
Usage: python an172.py [results/r172] [results/r166] [results/r170] [--max_videos N]"""
import sys, os, json, glob, collections
import numpy as np
pos = [a for a in sys.argv[1:] if not a.startswith('--') and not a.isdigit()]
D2 = pos[0] if len(pos) > 0 else 'results/r172'; D = pos[1] if len(pos) > 1 else 'results/r166'; DQ = pos[2] if len(pos) > 2 else 'results/r170'
MAXV = int(sys.argv[sys.argv.index('--max_videos') + 1]) if '--max_videos' in sys.argv else 0
EVMAX = 120; RNG = np.random.default_rng(172); NBOOT = 2000; TOP = 0.01; TOPS = 0.10; YOUNG = 0.5

def replay_end(score, ex, cap, nC):   # copied unchanged from an170.py
    order = np.argsort(ex, kind='stable'); bnd = np.searchsorted(ex[order], np.arange(nC + 1))
    drop = np.full(len(ex), -1, np.int64); st = np.zeros(0, np.int64)
    for k in range(nC):
        new = order[bnd[k]:bnd[k + 1]]; ids = np.concatenate([st, new]) if len(new) else st; c = int(cap[k])
        if len(ids) > c:
            keep = np.argpartition(-score[ids], c - 1)[:c] if c > 0 else np.zeros(0, np.int64)
            m = np.ones(len(ids), bool); m[keep] = False; drop[ids[m]] = k; st = ids[keep]
        else:
            st = ids
    return drop, np.sort(st)

def spread(sec, N, nC, within):   # copied unchanged from an170.py
    avail = np.bincount(sec, minlength=nC)
    lo, hi = 0, int(avail.max())
    while lo < hi:
        q = (lo + hi + 1) // 2
        if np.minimum(avail, q).sum() <= N: lo = q
        else: hi = q - 1
    quota = np.minimum(avail, lo); rest = N - quota.sum()
    extra = np.nonzero(avail > quota)[0]
    if rest > 0 and len(extra): quota[RNG.choice(extra, min(rest, len(extra)), replace=False)] += 1
    od = np.lexsort((-within, sec)); start = np.concatenate([[0], np.cumsum(avail)[:-1]])
    rank = np.empty(len(sec), np.int64); rank[od] = np.arange(len(sec)) - start[sec[od]]
    return np.nonzero(rank < quota[sec])[0]

def cell_usual(U, ex, key, nC):
    """b_cell: U minus the mean U of tokens with the same key that left the recent window at an earlier chunk (causal; no history at
    that key: the mean over all earlier tokens; nothing earlier: 0)."""
    order = np.argsort(ex, kind='stable'); bnd = np.searchsorted(ex[order], np.arange(nC + 1))
    nk = int(key.max()) + 1; s = np.zeros(nk); c = np.zeros(nk); out = np.zeros(len(U)); S_ = 0.0; C_ = 0
    for k in range(nC):
        ids = order[bnd[k]:bnd[k + 1]]
        if not len(ids): continue
        kk = key[ids]; g = S_ / C_ if C_ else 0.0
        base = np.where(c[kk] > 0, s[kk] / np.maximum(c[kk], 1), g); out[ids] = U[ids] - base
        np.add.at(s, kk, U[ids]); np.add.at(c, kk, 1); S_ += float(U[ids].sum()); C_ += len(ids)
    return out

def ranks(x):   # average ranks (ties share), 1-based
    od = np.argsort(x, kind='stable'); xs = x[od]; r = np.empty(len(x))
    b = np.concatenate([[0], np.nonzero(np.diff(xs))[0] + 1, [len(x)]])
    for i in range(len(b) - 1): r[od[b[i]:b[i + 1]]] = (b[i] + b[i + 1] + 1) / 2
    return r

def auroc(rk, pos_):
    n1 = int(pos_.sum()); n0 = len(rk) - n1
    return (rk[pos_].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan

Q = {}
for l in open('data/lvb_full_stream.jsonl'):
    q = json.loads(l); Q[q['id']] = q
RULES = ['current', 'random', 'spread_score', 'e_one', 'e_sal', 'e_top', 'e_shuf', 'e_cell', 'a_young', 'b_cell', 'current166']
# a_young is built from the r166 A log, so it is replayed with the r166 memory sizes and compared with the r166 logged memory (current166):
# r166 and r172 may run on different GPU types (bf16 not bitwise equal), so a_young vs current would mix two streams (smoke 2026-12-13).
per_video = {}; checks = []; s0 = collections.defaultdict(list); enr_top = []; nq_total = 0; top5_sal = []
files = sorted(f for f in glob.glob(f'{D2}/*.npz') if not f.endswith('.tmp.npz'))
if MAXV: files = files[:MAXV]
for f2 in files:
    v = os.path.basename(f2)[:-4]
    if not (os.path.exists(f'{D}/{v}.npz') and os.path.exists(f'{DQ}/{v}.qatt.npz')): print(f'{v}: missing r166 or r170, skipped', flush=True); continue
    Z2 = np.load(f2); M2 = json.load(open(f'{D2}/{v}.json')); Z = np.load(f'{D}/{v}.npz'); QA = np.load(f'{DQ}/{v}.qatt.npz')
    rows = [json.loads(l) for l in open(f'{DQ}/{v}.jsonl')]; qrows = [r for r in rows if r['kind'] == 'q']
    arr, ext, cell = Z2['arr'], Z2['ext'], Z2['cell'].astype(int); nC = int(M2['nC']); img = cell >= 0; NCELL = int(M2['NCELL'])
    assert np.array_equal(arr, Z['arr']) and np.array_equal(ext, Z['ext']) and np.array_equal(cell, Z['cell'].astype(int)), (v, 'token layout differs from r166')
    t = np.nonzero(ext >= 0)[0]; ex = ext[t].astype(np.int64); life = (ext[t] - arr[t]).astype(int); n = len(t); sec_t = arr[t].astype(np.int64)
    cand = t[img[t]]; rec_sec = np.unique(arr[img & (ext < 0)])
    key = np.where(cell[t] >= 0, cell[t], NCELL)
    evsec = {}
    for r in qrows:
        q = Q.get(r['id'], {})
        if q.get('ev_a') is None or q.get('ev_b') is None: continue
        a, b = sorted([float(q['ev_a']), float(q['ev_b'])])
        if b - a <= EVMAX: evsec[r['id']] = (int(np.floor(a)), max(int(np.ceil(b)), int(np.floor(a)) + 1))
    nq_total += len(qrows)
    vals = {r: [] for r in RULES}; evk = {r: [] for r in RULES}; t5 = {r: [] for r in RULES}; s0v = collections.defaultdict(list)
    for li in M2['store_layers']:
        for h in range(Z2[f'L{li}_U'].shape[0]):
            dr = Z2[f'L{li}_DROP'][h, t].astype(np.int64)
            cap = np.cumsum(np.bincount(ex, minlength=nC)[:nC]) - np.cumsum(np.bincount(dr[dr >= 0], minlength=nC)[:nC])
            U = Z2[f'L{li}_U'][h, t].astype(np.float64); N = int(cap[-1])
            U166 = Z[f'L{li}_U'][h, t].astype(np.float64); dr166 = Z[f'L{li}_DROP'][h, t].astype(np.int64)
            A = np.nan_to_num(Z[f'L{li}_A'][h, t].astype(np.float64)); Amax = A.shape[1]
            wa = np.ones(Amax); wa[:2] = YOUNG; Af = A * (np.arange(Amax)[None] < life[:, None])
            cap166 = np.cumsum(np.bincount(ex, minlength=nC)[:nC]) - np.cumsum(np.bincount(dr166[dr166 >= 0], minlength=nC)[:nC])
            scores = dict(random=RNG.random(n), b_cell=cell_usual(U, ex, key, nC),
                          **{f'e_{nm}': Z2[f'L{li}_UW_{nm}'][h, t].astype(np.float64) for nm in ('one', 'sal', 'top', 'shuf', 'cell')})
            d0, _ = replay_end(U, ex, cap, nC); d1, _ = replay_end(scores['e_one'], ex, cap, nC); d2, _ = replay_end(U166, ex, cap166, nC)
            checks.append(dict(video=v, layer=li, head=h, drop_match=float(np.mean(d0 == dr)), e_one_drop_match=float(np.mean(d1 == dr)), r166_drop_match=float(np.mean(d2 == dr166)),
                               U_vs_r166_maxrel=float(np.max(np.abs(U - U166) / np.maximum(np.abs(U166), 1e-6))), drop_eq_r166=float(np.mean(dr == dr166))))
            mem = dict(current=np.nonzero(dr < 0)[0], current166=np.nonzero(dr166 < 0)[0])
            for nm, s_ in scores.items(): mem[nm] = replay_end(s_, ex, cap, nC)[1]
            mem['a_young'] = replay_end((Af * wa[None]).sum(1), ex, cap166, nC)[1]
            mem['spread_score'] = spread(sec_t, N, nC, U)
            keep = {nm: np.zeros(len(cell), bool) for nm in RULES}
            for nm in RULES:
                keep[nm][t[mem[nm]]] = True
                kc = cell[t[mem[nm]]]; kc = kc[kc >= 0]
                if len(kc): t5[nm].append(np.sort(np.bincount(kc, minlength=NCELL))[-5:].sum() / len(kc))
            # step 0: in-chunk salience of the candidates (at arrival), and its position-only version (mean over the cell)
            sal = Z2[f'L{li}_SAL'][h, cand].astype(np.float64); cc = cell[cand]   # per chunk / mean of the chunk's visual tokens (= what the m172 weights use; review 172 #4)
            ch_ = arr[cand]; csum = np.bincount(ch_, weights=sal, minlength=nC); ccnt = np.bincount(ch_, minlength=nC); sal = sal / np.maximum(csum / np.maximum(ccnt, 1), 1e-30)[ch_]
            cmean = np.bincount(cc, weights=sal, minlength=NCELL) / np.maximum(np.bincount(cc, minlength=NCELL), 1)
            rk = dict(sal=ranks(sal), cell=ranks(cmean[cc]), U=ranks(Z2[f'L{li}_U'][h, cand].astype(np.float64)))
            ts = np.argpartition(-sal, max(1, int(round(TOPS * len(cand)))) - 1)[:max(1, int(round(TOPS * len(cand))))]
            top5_sal.append((v, np.sort(np.bincount(cc[ts], minlength=NCELL))[-5:].sum() / len(ts), 5 / NCELL))
            for r in qrows:
                att = QA[f"q{r['id']}_L{li}"][h].astype(np.float64)[cand]; tot = att.sum()
                if tot <= 0: continue
                kth = max(1, int(round(TOP * len(cand)))); top = np.argpartition(-att, kth - 1)[:kth]; ptop = np.zeros(len(cand), bool); ptop[top] = True
                for nm_, rr in rk.items(): s0v[nm_].append(auroc(rr, ptop))
                es = evsec.get(r['id'])
                if es is not None:
                    e = (arr[cand] >= es[0]) & (arr[cand] < es[1])
                    if e.any() and (~e).any(): enr_top.append((v, e[ts].mean() / e.mean()))
                    secs = np.arange(max(es[0], 0), min(es[1], nC)); secs = secs[~np.isin(secs, rec_sec)]   # as an169: clipped, recent-window seconds left out (review 172 #5)
                for nm in RULES:
                    kp = keep[nm][cand]; vals[nm].append((att[kp].sum() / tot, kp[top].mean()))
                    if es is not None and len(secs):
                        kept_s = np.unique(arr[cand][kp])
                        evk[nm].append(np.isin(secs, kept_s).mean())
    if not vals['current']: print(f'{v}: no usable question, skipped', flush=True); continue
    per_video[v] = {nm: [*np.mean(vals[nm], axis=0), np.mean(evk[nm]) if evk[nm] else np.nan, np.mean(t5[nm])] for nm in RULES}
    for nm_ in s0v: s0[nm_].append(np.nanmean(s0v[nm_]))
    print(f'{v}: done, {len(qrows)} questions', flush=True)

V = sorted(per_video); X = {nm: np.array([per_video[v][nm] for v in V]) for nm in RULES}
def boot(d):
    d = d[~np.isnan(d)]; i = RNG.integers(0, len(d), (NBOOT, len(d))); m = d[i].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
P = print
cm_ = {k_: min(c_[k_] for c_ in checks) for k_ in ('drop_match', 'e_one_drop_match', 'r166_drop_match', 'drop_eq_r166')}; umr = max(c_['U_vs_r166_maxrel'] for c_ in checks)
okr = cm_['drop_match'] >= 0.999 and cm_['e_one_drop_match'] >= 0.999 and cm_['r166_drop_match'] >= 0.999
P(f'\nvideos {len(V)}, questions {nq_total}, units {len(checks)}')
P(f'CHECK replay of U vs logged drops min {cm_["drop_match"]:.5f}; replay of e_one vs logged drops min {cm_["e_one_drop_match"]:.5f}; r166 U vs r166 drops min {cm_["r166_drop_match"]:.5f} -> {"pass" if okr else "FAIL: nothing below is decided"}')
P(f'  same stream as the T009 log: drops equal to r166 min {cm_["drop_eq_r166"]:.5f}, U max rel. diff {umr:.2e} (a_young uses r166 A)')
P('\nSTEP 0: does in-chunk salience mean anything? AUROC for the question\'s top-1% read tokens (mean over videos)')
S0 = {k_: np.array(s0[k_]) for k_ in s0}
for k_, lab in (('sal', 'in-chunk salience / chunk mean'), ('cell', 'cell average of salience (position only)'), ('U', 'current score U (reference)')):
    P(f'  {lab:42s} {S0[k_].mean():.3f}')
d_sc = boot(S0['sal'] - S0['cell'])
P(f'  salience - cell average {d_sc[0]:+.3f} [{d_sc[1]:+.3f}, {d_sc[2]:+.3f}]')
ev_ = np.array([e for _, e in enr_top]); t5_ = np.array([x for _, x, _ in top5_sal]); ch_ = np.mean([c for _, _, c in top5_sal])
P(f'  top-10% salience tokens: evidence enrichment median {np.median(ev_):.2f} ({len(ev_)} question-units); top-5 cells share {t5_.mean():.3f} (chance {ch_:.3f})')
P('\nSTEP 1: replayed memories at the end of the video')
P(f'  {"memory":13s} {"attention kept":>15s} {"read tokens kept":>17s} {"evidence s kept":>16s} {"top-5 cells":>12s}')
for nm in RULES:
    x = X[nm]; P(f'  {nm:13s} {x[:, 0].mean():15.3f} {x[:, 1].mean():17.3f} {np.nanmean(x[:, 2]):16.3f} {x[:, 3].mean():12.3f}')
P('differences, video-level bootstrap (attention kept | evidence seconds kept):')
D_ = {}
pairs = [(r_, 'current') for r_ in ('e_one', 'e_sal', 'e_top', 'e_shuf', 'e_cell', 'b_cell', 'spread_score')] + [('a_young', 'current166')] + \
        [('e_sal', 'e_shuf'), ('e_sal', 'e_cell'), ('e_top', 'e_shuf'), ('e_top', 'e_cell')]
for a_, b_ in pairs:
    d = boot(X[a_][:, 0] - X[b_][:, 0]); de = boot(X[a_][:, 2] - X[b_][:, 2]); D_[f'{a_}-{b_}'] = dict(att=d, ev=de)
    P(f'  {a_:8s} - {b_:8s} {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | {de[0]:+.3f} [{de[1]:+.3f}, {de[2]:+.3f}]')
metas = [json.load(open(f'{D2}/{v}.json')) for v in V]; okm = all(m['smoke'].get('pass', False) for m in metas)
P(f'CHECK m172 per-video checks all pass: {okm} (r166 vs r172 drops equal {cm_["drop_eq_r166"]:.3f}: different GPU types; a_young is compared inside r166)')
GATE = okr and okm   # review 172 #6: nothing is labelled unless the checks pass
P('RULES (tasks/T017 section 4, written 2026-12-13 before any run):')
dec = dict(salience_content=('not decided (checks failed)' if not GATE else 'beyond position' if d_sc[1] > 0 else 'position only or unclear'))
P(f'  step 0: salience carries content beyond position (CI of salience - cell average above 0): {dec["salience_content"]}')
cands = []
for r_ in ('e_sal', 'e_top', 'a_young', 'b_cell'):
    ref_ = 'current166' if r_ == 'a_young' else 'current'; d = D_[f'{r_}-{ref_}']['att']; ok = d[0] >= 0.03 and d[1] > 0
    if r_ in ('e_sal', 'e_top'):
        cs = D_[f'{r_}-e_shuf']['att'][1] > 0 and D_[f'{r_}-e_cell']['att'][1] > 0
        lab = 'candidate (content)' if ok and cs else 'gain but not content-specific' if ok else 'no'
    else: lab = 'candidate' if ok else 'no'
    conc = D_[f'{r_}-{ref_}']['ev'][0] < -0.05
    if not GATE: lab = 'not decided (checks failed)'
    dec[r_] = dict(label=lab, concentrates=bool(conc))
    P(f'  {r_:8s}: {lab}{"; evidence seconds kept drops > 0.05 (concentrates memory)" if conc else ""}')
P('  a candidate goes to one accuracy run only after asking both humans; target evidence enrichment 1.20 (ovo-170): gains are on what questions read')
out = 'smoke_salience_votes.json' if MAXV else 'salience_votes.json'
json.dump(dict(per_video={v: {nm: list(map(float, per_video[v][nm])) for nm in RULES} for v in V}, checks=checks, diffs=D_,
               step0={k_: S0[k_].tolist() for k_ in S0}, step0_diff=d_sc, decisions=dec), open(f'{D2}/{out}', 'w'), indent=1)
