"""ovo-25 analysis (pre-registered in reports/_25_PREREG_description_attention_retention_premise.md). Usage: python analyze_r25.py <outdir>"""
import sys, json, glob, os, numpy as np
OD = sys.argv[1]; rng = np.random.default_rng(0)
def top(vals, f=0.2):
    k = max(1, int(np.ceil(f * len(vals)))); return np.argsort(-vals, kind='stable')[:k], k
V = {}
for f in sorted(glob.glob(f'{OD}/v/*.jsonl')):
    v = os.path.basename(f)[:-6]; rows = [json.loads(l) for l in open(f)]; z = np.load(f'{OD}/v/{v}.npz')
    qs = [r for r in rows if r['kind'] == 'q']; evr = {r['ev']: r for r in rows if r['kind'] == 'event'}
    fz = dict(zip(z['fz_tid'].tolist(), z['fz_use'].tolist())); rep = dict(zip(z['g_mem'].tolist(), z['g_rep'].tolist()))
    qk = sorted(int(k[1:-4]) for k in z.files if k.startswith('q') and k.endswith('_tid'))
    fin = {k: set(z[f'q{k}_tid'].tolist()) for k in qk}
    E = {}
    ev = z['e_ev'].astype(int)
    for ei in np.unique(ev):
        m = ev == ei; t = z['e_tid'][m].astype(np.int64); a = z['e_attr'][m]; av = z['e_attrv'][m]; ch = z['e_chk'][m].astype(int)
        u = np.array([fz.get(int(x), np.nan) for x in t]); u = np.where(np.isnan(u), z['e_use'][m], u)
        E[int(ei)] = dict(tid=t, attr=a, attrv=av, use=u, chk=ch, row=evr.get(int(ei)))
    V[v] = dict(q=qs, E=E, fin=fin, rep=rep)
def surv(V_, t, k):
    F_ = V_['fin'][k]; r = V_['rep']; return np.array([(x in F_) or (r.get(int(x), x) in F_) for x in t])
# Q1 redundancy
ov, ovv, sa, sb, nev = {}, {}, {}, {}, 0
for v, D in V.items():
    kq = max(D['fin']) if D['fin'] else None; o_, ov_, s1, s0 = [], [], [0, 0], [0, 0]
    for ei, e in D['E'].items():
        n = len(e['tid'])
        if n < 10: continue
        ta, k = top(e['attr']); tu, _ = top(e['use']); tv, _ = top(e['attrv'])
        o_.append(len(set(ta) & set(tu)) / k); ov_.append(len(set(tv) & set(tu)) / k); nev += 1
        if kq is not None:
            s = surv(D, e['tid'], kq); s1[0] += int(s[ta].sum()); s1[1] += k; s0[0] += int(s.sum()); s0[1] += n
    ov[v] = o_; ovv[v] = ov_; sa[v] = s1; sb[v] = s0
assert any(ov.values()), 'no event with >= 10 present tokens'
allov = np.concatenate([np.array(x) for x in ov.values() if x]); allovv = np.concatenate([np.array(x) for x in ovv.values() if x])
SA = sum(x[0] for x in sa.values()) / max(1, sum(x[1] for x in sa.values())); SB = sum(x[0] for x in sb.values()) / max(1, sum(x[1] for x in sb.values()))
print(f'Q1 events with >=10 present tokens: {nev}; top-20% overlap attr vs frozen later-use: median {np.median(allov):.3f} mean {allov.mean():.3f}; attrv vs use median {np.median(allovv):.3f}')
print(f'Q1 survive to question time (self or group representative): top-20% by attr {SA:.3f}; all event tokens {SB:.3f}')
# Q2 evidence targeting
P = {}
for v, D in V.items():
    out = []
    for x in D['q']:
        if x['ev_a'] is None or x['ev_b'] is None: continue
        ea, eb = sorted([float(x['ev_a']), float(x['ev_b'])]); ne = ha = hu = hv = ex = 0; lost = [0, 0, 0, 0.0]
        kq = x['nvis'] - 1
        for ei, e in D['E'].items():
            if e['row'] is not None and e['row']['k'] > kq: continue   # only descriptions written before the question
            m = (e['chk'] < eb) & (e['chk'] + 1 > ea)
            if not m.any() or len(e['tid']) < 1: continue
            ta, k = top(e['attr']); tu, _ = top(e['use']); tv, _ = top(e['attrv'])
            ia = np.zeros(len(e['tid']), bool); ia[ta] = True; iu = np.zeros_like(ia); iu[tu] = True; iv = np.zeros_like(ia); iv[tv] = True
            ne += int(m.sum()); ha += int((m & ia).sum()); hu += int((m & iu).sum()); hv += int((m & iv).sum()); ex += m.sum() * k / len(e['tid'])
            if kq in D['fin']:
                s = surv(D, e['tid'], kq); l_ = m & ~s; lost[0] += int(l_.sum()); lost[1] += int((l_ & ia).sum()); lost[2] += int((l_ & iu).sum()); lost[3] += float(l_.sum() * k / len(e['tid']))
        if ne: out.append(dict(id=x['id'], correct=x['correct'], ne=ne, ha=ha / ne, hu=hu / ne, hv=hv / ne, ex=ex / ne, lost=lost))
    P[v] = out
allq = [q for o in P.values() for q in o]; vids = [v for v in P if P[v]]
def boot(fn, nb=2000):
    est = fn(vids); bs = [fn(list(rng.choice(vids, len(vids)))) for _ in range(nb)]; return est, np.percentile(bs, [2.5, 97.5])
def mean_of(key):
    return lambda vs: np.mean([q[key] for v in vs for q in P[v]])
d_au = lambda vs: np.mean([q['ha'] - q['hu'] for v in vs for q in P[v]])
ratio = lambda vs: np.mean([q['ha'] for v in vs for q in P[v]]) / np.mean([q['ex'] for v in vs for q in P[v]])
n_noev = sum(1 for D in V.values() for x in D['q']) - len(allq)
print(f'Q2 questions with evidence tokens present at attribution: {len(allq)} (excluded {n_noev}); videos {len(vids)}')
ST = {}
for nm, fn in [('hit attr', mean_of('ha')), ('hit later-use', mean_of('hu')), ('hit attrv', mean_of('hv')), ('expected (random 20%)', mean_of('ex')),
               ('hit attr - hit later-use', d_au), ('hit attr / expected', ratio)]:
    e_, ci = boot(fn); ST[nm] = (e_, ci); print(f'Q2 {nm}: {e_:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]')
# Q3 report only
for c_ in (0, 1):
    L = [q['lost'] for q in allq if q['correct'] == c_]; t0 = sum(l[0] for l in L)
    print(f'Q3 store A {"correct" if c_ else "wrong"}: evidence tokens lost by question time {t0}; share flagged by attr top-20% {sum(l[1] for l in L) / max(1, t0):.3f}, by later-use top-20% {sum(l[2] for l in L) / max(1, t0):.3f}, random expectation {sum(l[3] for l in L) / max(1, t0):.3f}')
sh = [e['row'] for D in V.values() for e in D['E'].values() if e['row']]
for k_ in ('share_event', 'share_store', 'share_recent', 'share_sink', 'share_self'): print(f'attention share {k_}: mean {np.mean([r[k_] for r in sh]):.3f}')
print('present fraction of event visual tokens at attribution: mean %.3f' % np.mean([r['n_present'] / max(1, r['n_total']) for r in sh]))
acc = np.mean([x['correct'] for D in V.values() for x in D['q']]); print(f'store A accuracy on these questions: {acc*100:.1f} ({sum(len(D["q"]) for D in V.values())} q)')
# verdict
# report only: where attribution's top 20% sits (token kind at attribution, relative position inside the event)
KN = {1: 'store representative', 2: 'recent window', 4: 'pending (left window, not grouped)'}
tk = {kk: [0, 0] for kk in KN}; rp_a, rp_all = [], []
for v, D in V.items():
    z = np.load(f'{OD}/v/{v}.npz'); ev_ = z['e_ev'].astype(int); kd_ = z['e_kind'].astype(int)
    for ei, e in D['E'].items():
        if len(e['tid']) < 10: continue
        kd = kd_[ev_ == ei]; ta, k = top(e['attr']); r = e['row']
        for kk in KN: tk[kk][0] += int((kd[ta] == kk).sum()); tk[kk][1] += int((kd == kk).sum())
        if r: rel = (e['chk'] - r['a'] + 0.5) / max(1, r['b'] - r['a']); rp_a.append(rel[ta].mean()); rp_all.append(rel.mean())
for kk, nm in KN.items(): print(f'kind {nm}: share of attr top-20% {tk[kk][0] / max(1, sum(x[0] for x in tk.values())):.3f}; share of all present {tk[kk][1] / max(1, sum(x[1] for x in tk.values())):.3f}')
print(f'relative position inside event (0 = start, 1 = end): attr top-20% mean {np.mean(rp_a):.3f}; all present tokens {np.mean(rp_all):.3f}')
for kk, nm in KN.items():
    H_ = [0, 0, 0.0]
    for v, D in V.items():
        z = np.load(f'{OD}/v/{v}.npz'); ev_ = z['e_ev'].astype(int); kd_ = z['e_kind'].astype(int)
        for x in D['q']:
            if x['ev_a'] is None or x['ev_b'] is None: continue
            ea, eb = sorted([float(x['ev_a']), float(x['ev_b'])])
            for ei, e in D['E'].items():
                if e['row'] is not None and e['row']['k'] > x['nvis'] - 1: continue
                kd = kd_[ev_ == ei]; m = (e['chk'] < eb) & (e['chk'] + 1 > ea) & (kd == kk)
                if not m.any(): continue
                ta, k = top(e['attr']); ia = np.zeros(len(e['tid']), bool); ia[ta] = True
                H_[0] += int(m.sum()); H_[1] += int((m & ia).sum()); H_[2] += float(m.sum() * k / len(e['tid']))
    print(f'Q2 by kind {nm}: evidence tokens {H_[0]}, hit attr {H_[1] / max(1, H_[0]):.3f}, expected {H_[2] / max(1, H_[0]):.3f}')
k1 = np.median(allov) > 0.6 or SA > 0.6
k2 = (ST['hit attr'][0] < 1.2 * ST['expected (random 20%)'][0]) or (ST['hit attr - hit later-use'][0] <= 0)
pas = (not k1) and ST['hit attr'][0] >= 1.5 * ST['expected (random 20%)'][0] and ST['hit attr - hit later-use'][1][0] > 0
print('VERDICT', 'KILL (redundant)' if k1 else ('KILL (no evidence targeting)' if k2 else ('PASS' if pas else 'WEAK (between kill and pass)')))
