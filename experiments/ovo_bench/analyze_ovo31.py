# ovo-31 (ideation 12, card 4 premise): is "this second will be asked about" predictable from question-free frame features?
# prereg reports/_31_PREREG_askability_premise.md. CPU only. Leave-video-out (5 folds over videos) on LVBench itself.
import os, sys, json, math, glob, time, argparse
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument('--feat', default='results/r31/feat'); ap.add_argument('--out', default='results/r31')
ap.add_argument('--npca', type=int, default=128); ap.add_argument('--nboot', type=int, default=2000); ap.add_argument('--mlp', type=int, default=1)
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; os.chdir(B)
Q = [json.loads(l) for l in open('data/lvb_full_stream.jsonl')]
byv = {}
for x in Q: byv.setdefault(x['video_rel'], []).append(x)
need = {v: max(max(1, int(math.floor(float(x['realtime']) + 1e-6))) for x in qs) for v, qs in byv.items()}
vids = sorted(v for v in byv if os.path.exists(f'{args.feat}/{v}.npz'))
P = []; log = lambda s: (print(s, flush=True), P.append(s))
log(f'videos with features {len(vids)} / {len(byv)}')
THRS = [120, 30, 300, None]          # primary 120 s (as ovo-26); None = every span (literal card label)
def labels(v, n, thr):
    lab = np.zeros(n, np.int8)
    for x in byv[v]:
        if x['ev_a'] is None or x['ev_b'] is None: continue
        a, b = sorted([float(x['ev_a']), float(x['ev_b'])])
        if thr is not None and b - a > thr: continue
        lab[max(0, int(math.floor(a))):min(n - 1, int(math.floor(b))) + 1] = 1
    return lab
def runz(c):   # causal running z-score (record writer rule: mean/sd of earlier values, needs >= 10)
    z = np.zeros(len(c)); n = 0; mu = 0.0; m2 = 0.0
    for i, x in enumerate(c):
        if n >= 10: z[i] = (x - mu) / max(math.sqrt(m2 / (n - 1)), 1e-6)
        n += 1; d = x - mu; mu += d / n; m2 += d * (x - mu)
    return z
EMB, SIMPLE, POS, LAB, VID, KK = [], [], [], {t: [] for t in THRS}, [], []
SN = ['merger mean norm', 'merger cos to previous second', 'merger cos to mean of previous 10 s', 'merger cos drop running z',
      'token norm mean', 'token norm sd', 'token direction coherence', 'layer-23 cos to previous chunk (ovo-18 log)',
      'layer-23 cos running z (ovo-18 rule)', 'log seconds since last event start (ovo-18 events)']
PN = ['relative position', 'relative position squared', 'log seconds from start', 'log video length']
for vi, v in enumerate(vids):
    d = np.load(f'{args.feat}/{v}.npz'); M = d['mean'].astype(np.float32); st = d['stats']; n = len(M); assert n == need[v], (v, n, need[v])
    U = M / np.linalg.norm(M, axis=1, keepdims=True)
    cprev = np.r_[1.0, (U[1:] * U[:-1]).sum(1)]
    cs = np.cumsum(np.r_[np.zeros((1, M.shape[1])), U], 0); ctx = np.zeros(n)
    for k in range(1, n):
        a = max(0, k - 10); m = (cs[k] - cs[a]) / (k - a); ctx[k] = U[k] @ m / max(np.linalg.norm(m), 1e-9)
    ctx[0] = 1.0
    r = json.load(open(f'results/lvb_s18/rec/{v}.json')); c23 = np.array(r['cos'], np.float64)   # c23[j] = cos(chunk j+1, chunk j)
    assert len(c23) in (n - 1, n), (v, n, len(c23))   # ovo-18 streamed n or n+1 chunks (same chunk starts)
    l23 = np.ones(n); l23[1:] = c23[:n - 1]
    starts = sorted(int(e[0]) for e in r['events']); since = np.zeros(n); j = 0; last = 0
    for k in range(n):
        while j < len(starts) and starts[j] <= k: last = starts[j]; j += 1
        since[k] = k - last
    S = np.c_[np.linalg.norm(M, axis=1), cprev, ctx, -runz(cprev), st[:, 0], st[:, 1], st[:, 2], l23, -runz(l23), np.log1p(since)]
    k = np.arange(n); rel = (k + 0.5) / n
    Pp = np.c_[rel, rel ** 2, np.log1p(k), np.full(n, math.log(n))]
    EMB.append(d['mean']); SIMPLE.append(S); POS.append(Pp); VID.append(np.full(n, vi)); KK.append(k)
    for t in THRS: LAB[t].append(labels(v, n, t))
EMB = np.concatenate(EMB); SIMPLE = np.concatenate(SIMPLE); POS = np.concatenate(POS); VID = np.concatenate(VID); KK = np.concatenate(KK)
LAB = {t: np.concatenate(LAB[t]) for t in THRS}; N = len(VID); nV = len(vids)
log(f'seconds {N}; base rate per label: ' + ', '.join(f'{t if t else "all"} s: {LAB[t].mean():.4f}' for t in THRS))
rng = np.random.RandomState(0); perm = rng.permutation(nV); fold_of_v = np.zeros(nV, int); fold_of_v[perm] = np.arange(nV) % 5; FOLD = fold_of_v[VID]
def pca_fold(tr):
    idx = np.random.RandomState(1).choice(np.where(tr)[0], min(50000, int(tr.sum())), replace=False)
    X = EMB[idx].astype(np.float32); mu = X.mean(0); _, _, Vt = np.linalg.svd(X - mu, full_matrices=False); W = Vt[:args.npca].T
    Z = np.zeros((N, args.npca), np.float32)
    for a in range(0, N, 50000): Z[a:a + 50000] = (EMB[a:a + 50000].astype(np.float32) - mu) @ W
    return Z
ZF = {}
for f in range(5): ZF[f] = pca_fold(FOLD != f); log(f'fold {f}: PCA done, held-out videos {int((fold_of_v == f).sum())}')
def feats(name, f):
    if name == 'position only': return POS
    if name == 'simple stats only': return SIMPLE
    if name == 'simple stats + position': return np.c_[SIMPLE, POS]
    if name == 'embedding + simple stats (no position)': return np.c_[ZF[f], SIMPLE]
    if name == 'embedding + simple stats + position': return np.c_[ZF[f], SIMPLE, POS]
def heldout(name, y, kind='logreg'):
    s = np.zeros(N)
    for f in range(5):
        X = feats(name, f); tr = FOLD != f; te = ~tr; sc = StandardScaler().fit(X[tr])
        if kind == 'logreg': m = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
        else: m = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=True, max_iter=60, random_state=0).fit(sc.transform(X[tr]), y[tr])
        s[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return s
def per_video(s, y):
    out = np.full(nV, np.nan)
    for vi in range(nV):
        m = VID == vi; p = int(y[m].sum())
        if p >= 5 and m.sum() - p >= 5: out[vi] = roc_auc_score(y[m], s[m])
    return out
def top20(s, y):
    out = np.full(nV, np.nan)
    for vi in range(nV):
        m = VID == vi; p = int(y[m].sum())
        if p >= 5 and m.sum() - p >= 5:
            ss = s[m]; yy = y[m]; kk = max(1, int(0.2 * len(ss))); out[vi] = yy[np.argsort(-ss)[:kk]].mean()
    return out
BR = np.random.RandomState(7).randint(0, nV, size=(args.nboot, nV))
def boot_mean(a):
    a = np.asarray(a, float); ok = ~np.isnan(a); est = np.nanmean(a)
    bs = [np.nanmean(a[b]) for b in BR]
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), int(ok.sum())
def pooled_ci(s, y, nb=400):
    est = roc_auc_score(y, s); vs = [np.where(VID == vi)[0] for vi in range(nV)]; bs = []
    for b in BR[:nb]:
        idx = np.concatenate([vs[i] for i in b]); bs.append(roc_auc_score(y[idx], s[idx]))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
MODELS = ['position only', 'simple stats only', 'simple stats + position', 'embedding + simple stats (no position)', 'embedding + simple stats + position']
PRIMARY = 'embedding + simple stats + position'
res = {}; scores = {}
for t in THRS:
    y = LAB[t]; tl = f'{t} s' if t else 'all spans'; log(f'\n== label: evidence spans <= {tl}; base rate {y.mean():.4f} ==')
    log('model | mean within-video AUROC [95% CI] (n videos) | top-20% evidence hit (base rate) | pooled AUROC')
    pvs = {}
    kinds = [(m, 'logreg') for m in MODELS] + ([(PRIMARY, 'mlp')] if (args.mlp and t == 120) else [])
    base_v = np.array([y[VID == vi].mean() for vi in range(nV)])
    for name, kind in kinds:
        t0 = time.time(); s = heldout(name, y, kind); key = name + (' [MLP]' if kind == 'mlp' else '')
        pv = per_video(s, y); pvs[key] = pv; e = boot_mean(pv); h = top20(s, y)
        if t == 120 and name == PRIMARY and kind == 'logreg':
            pe = pooled_ci(s, y); ps = f'{pe[0]:.3f} [{pe[1]:.3f}, {pe[2]:.3f}]'; scores['primary'] = s
        else: ps = f'{roc_auc_score(y, s):.3f}'
        if t == 120: scores[key] = s
        log(f'{key} | {e[0]:.3f} [{e[1]:.3f}, {e[2]:.3f}] ({e[3]}) | {np.nanmean(h):.3f} ({np.nanmean(base_v[~np.isnan(h)]):.3f}) | {ps}   ({time.time() - t0:.0f} s)')
        res[f'{tl}|{key}'] = dict(auroc=e[:3], n_videos=e[3], top20=float(np.nanmean(h)), pooled=float(roc_auc_score(y, s)))
    for a_, b_ in [(PRIMARY, 'position only'), ('embedding + simple stats (no position)', 'position only'), (PRIMARY, 'simple stats + position')]:
        d_ = pvs[a_] - pvs[b_]; e = boot_mean(d_); log(f'paired per-video difference: {a_} minus {b_} = {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]; videos where higher {int(np.nansum(d_ > 0))}/{e[3]}')
        res[f'{tl}|diff|{a_} - {b_}'] = e[:3]
    if t == 120:
        log('\n-- single feature, raw within-video AUROC (no fitting; 0.5 = none, <0.5 = reversed) --')
        for i, nm in enumerate(SN): e = boot_mean(per_video(SIMPLE[:, i], y)); log(f'{nm}: {e[0]:.3f} [{e[1]:.3f}, {e[2]:.3f}]')
        for i, nm in enumerate(PN[:1]): e = boot_mean(per_video(POS[:, i], y)); log(f'{nm}: {e[0]:.3f} [{e[1]:.3f}, {e[2]:.3f}]')
        pvp = pvs[PRIMARY]; e = boot_mean(pvp)
        bar = e[0] >= 0.58; beats = res[f'{tl}|diff|{PRIMARY} - position only'][1] > 0
        verdict = 'killed' if not bar else ('positive' if beats else 'mixed')
        log(f'\nPRE-REGISTERED: primary held-out mean within-video AUROC {e[0]:.3f} [{e[1]:.3f}, {e[2]:.3f}] vs kill line 0.58 -> {"pass" if bar else "KILL"}; primary minus position CI lower > 0: {beats}; verdict {verdict}')
        res['verdict'] = verdict
# per-question diagnostic (primary label, primary model): percentile of the evidence seconds' held-out score within the video (0.5 = chance)
s = scores['primary']; rows = []
for vi, v in enumerate(vids):
    m = VID == vi; sv = s[m]; rk = (np.argsort(np.argsort(sv)) + 0.5) / len(sv)
    for x in byv[v]:
        if x['ev_a'] is None or x['ev_b'] is None: continue
        a, b = sorted([float(x['ev_a']), float(x['ev_b'])])
        if b - a > 120: continue
        k0 = max(0, int(math.floor(a))); k1 = min(len(sv) - 1, int(math.floor(b))); rows.append((x['task'], float(rk[k0:k1 + 1].mean()), vi, x['id']))
log('\n-- per question (spans <= 120 s): mean within-video percentile of held-out score over its evidence seconds (0.5 = chance) --')
tasks = sorted(set(r[0] for r in rows))
for tk in tasks + ['all']:
    rr = [r for r in rows if tk == 'all' or r[0] == tk]; pv = np.full(nV, np.nan)
    for vi in range(nV):
        z = [r[1] for r in rr if r[2] == vi]
        if z: pv[vi] = np.mean(z)
    e = boot_mean(pv); log(f'{tk}: {e[0]:.3f} [{e[1]:.3f}, {e[2]:.3f}]  n questions {len(rr)}, videos {e[3]}; share of questions above 0.5: {np.mean([r[1] > 0.5 for r in rr]):.3f}')
json.dump(dict(res={k: (list(map(float, v)) if isinstance(v, tuple) else v) for k, v in res.items()}, per_question=rows), open(f'{args.out}/analysis_ovo31.json', 'w'), default=float)
np.savez_compressed(f'{args.out}/heldout_scores_primary.npz', score=scores['primary'], vid=VID, k=KK, y120=LAB[120], vids=np.array(vids))
open(f'{args.out}/analysis_ovo31.txt', 'w').write('\n'.join(P) + '\n'); print('ALL_DONE')
