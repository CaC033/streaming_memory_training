"""ovo-38 counting analysis. usage: python an38c.py results/r38 [count.jsonl] -> an38c_*.json/csv
labels: 16-s high-res caption blocks (memory_splice/results/lvb_cap_hr) mentioning the counted thing (count_q.json head/unit/syn;
ordinal questions: keywords from qsel38_count.json). Every second inherits its block's label."""
import sys, os, json, re, glob, numpy as np, csv
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
D = sys.argv[1]; FN = sys.argv[2] if len(sys.argv) > 2 else 'count.jsonl'
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'; FULL = [3, 7, 11, 15, 19, 23, 27, 31]
CQ = {d['id']: d for d in json.load(open(f'{B}/ovo_bench/analysis_rootcause/count_q.json'))}
SEL = {int(k): v for k, v in json.load(open(f'{B}/ovo_bench/data/qsel38_count.json'))['q'].items()}
rows = {}
for l in open(f'{D}/{FN}'):
    r = json.loads(l); rows.setdefault(r['id'], r)
rows = [r for r in rows.values() if os.path.exists(f'{D}/npz/{r["id"]}_count.npz') and r['id'] not in {1599, 3479, 3485, 2810}]; print('count rows', len(rows))
CAP = {}
def terms(i):
    d = CQ.get(i) or SEL[i]; t = [d.get('head') or '', d.get('unit') or ''] + list(d.get('syn') or [])
    return sorted({w.lower().strip() for w in t if w and w.strip()})
def hit(text, ts):
    s = text.lower()
    for w in ts:
        if ' ' in w:
            if w in s: return True
        elif re.search(r'\b' + re.escape(w) + r'(s|es)?\b', s): return True
    return False
for r in rows:
    v = r['video']
    if v not in CAP: CAP[v] = json.load(open(f'{B}/memory_splice/results/lvb_cap_hr/{v}.json'))
    c = CAP[v]; z0 = np.load(f'{D}/npz/{r["id"]}_count.npz'); z = {k: z0[k] for k in z0.files}; ks = z['ks']; ts = terms(r['id']); lab = np.zeros(len(ks), int); blk = np.full(len(ks), -1)
    for j, k in enumerate(ks):
        for bi, (t0, t1) in enumerate(c['chunk_times']):
            if t0 <= k + 0.25 < t1: lab[j] = int(hit(c['captions'][bi], ts)); blk[j] = bi; break
    on = np.cumsum(np.r_[lab[0], np.maximum(np.diff(lab), 0)] > 0)
    r.update(lab=lab, blk=blk, onsets=on, terms=ts, z=z)
    r['C_right'] = int(np.argmax(r['lgC']) == r['gt']); r['Q_right'] = int(np.argmax(r['lgQ']) == r['gt'])
def boot_mean(vals, vids, B_=2000):
    vals = np.asarray(vals, float); vids = np.asarray(vids); u = np.unique(vids); rg = np.random.default_rng(0); out = []
    ix = {v: np.where(vids == v)[0] for v in u}
    for _ in range(B_): out.append(vals[np.concatenate([ix[v] for v in rg.choice(u, len(u))])].mean())
    return float(vals.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
F3 = lambda t: '%.3f [%.3f, %.3f]' % t
OUT = {}
print('label stats: questions with both classes', sum(1 for r in rows if 0 < r['lab'].sum() < len(r['lab'])), '/', len(rows), '; mean positive share %.2f' % np.mean([r['lab'].mean() for r in rows]))
OUT['labels'] = [dict(id=r['id'], grp=r['grp'], kind=r['kind'], n=len(r['lab']), pos=int(r['lab'].sum()), onsets=int(r['onsets'][-1]), terms=r['terms']) for r in rows]
# ---- 1. presence: within-question AUROC of (a) trained bilinear probe, (b) zero-shot cosine to the counted-word representation, (c) answer-time attention
def wq_auc(score_by_q, flt):
    out = []
    for r in rows:
        if not flt(r) or r['id'] not in score_by_q: continue
        y = r['lab']
        if y.sum() >= 2 and (len(y) - y.sum()) >= 2: out.append((r['id'], r['video'], roc_auc_score(y, score_by_q[r['id']])))
    return out
GR = {'D2': lambda r: r['grp'] == 'D2', 'right': lambda r: r['grp'] == 'right', 'all': lambda r: True}
def report(name, S):
    res = {}
    for g, flt in GR.items():
        a = wq_auc(S, flt)
        if len(a) >= 3: res[g] = (len(a),) + boot_mean([x[2] for x in a], [x[1] for x in a])
    OUT.setdefault('presence', {})[name] = res
    print('  %-40s ' % name + '  '.join(f'{g} n={v[0]} {F3(v[1:])}' for g, v in res.items()))
have_u = [r for r in rows if np.abs(r['z']['unit']).sum() > 0]
print('1. presence (within-question AUROC; labels from 16-s caption blocks); questions with counted-word representation', len(have_u))
rng = np.random.default_rng(0)
others = {r['id']: next(o for o in rng.permutation(rows) if o['video'] != r['video']) for r in rows}
def other_feat(r, key):
    o = others[r['id']]['z'][key]; n = len(r['lab']); return np.concatenate([o] * (n // len(o) + 1))[:n]
for li, L in enumerate(FULL):
    cos = {r['id']: (lambda X, u: (X @ u) / (np.linalg.norm(X, axis=1) * np.linalg.norm(u) + 1e-9))(r['z']['vis'][:, li].astype(float), r['z']['unit'][li].astype(float)) for r in have_u}
    report(f'zero-shot cosine, layer {L}', cos)
    if L in (3, 15, 23, 31):
        cos_o = {r['id']: (lambda X, u: (X @ u) / (np.linalg.norm(X, axis=1) * np.linalg.norm(u) + 1e-9))(other_feat(r, 'vis')[:, li].astype(float), r['z']['unit'][li].astype(float)) for r in have_u}
        report(f'  other-video frames, layer {L}', cos_o)
# trained bilinear probe, grouped CV by video
def probe(li, feat='vis', shuffle=False, other=False, seed=0):
    X, y, g, qid = [], [], [], []; rg = np.random.default_rng(seed)
    for r in have_u:
        F_ = (other_feat(r, feat) if other else r['z'][feat])[:, li].astype(np.float32) * r['z']['unit'][li].astype(np.float32)[None]
        lab = np.roll(r['lab'], rg.integers(1, len(r['lab']))) if shuffle else r['lab']
        X.append(F_); y.append(lab); g += [r['video']] * len(lab); qid += [r['id']] * len(lab)
    X = np.concatenate(X); y = np.concatenate(y); g = np.array(g); qid = np.array(qid); pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        sc = StandardScaler().fit(X[tr]); p = PCA(128, random_state=0).fit(sc.transform(X[tr]))
        clf = LogisticRegression(C=0.1, max_iter=2000).fit(p.transform(sc.transform(X[tr])), y[tr]); pred[te] = clf.decision_function(p.transform(sc.transform(X[te])))
    S = {i: pred[qid == i] for i in np.unique(qid)}
    return S
for li, L in enumerate(FULL):
    if L not in (7, 15, 23, 31): continue
    report(f'bilinear probe, layer {L}', probe(li)); report(f'  same, other-video frames, layer {L}', probe(li, other=True))
    report(f'  same, chunk-end token, layer {L}', probe(li, feat='end'))
# shuffled-label baseline: train on circularly shifted labels, evaluate against the shifted labels
def report_shuf(li, L):
    rg = np.random.default_rng(1); sh = {r['id']: np.roll(r['lab'], rg.integers(1, len(r['lab']))) for r in have_u}
    keep = {r['id']: r['lab'] for r in have_u}
    for r in have_u: r['lab'] = sh[r['id']]
    S = probe(li); report(f'  shuffled labels, layer {L}', S)
    for r in have_u: r['lab'] = keep[r['id']]
for li, L in enumerate(FULL):
    if L in (15, 23): report_shuf(li, L)
for li, L in enumerate(FULL):
    for which in ('last', 'mean'):
        S = {r['id']: r['z'][f'attC_{which}'][li, :, :len(r['lab'])].astype(float).mean(0) for r in rows}
        if L in (11, 15, 19, 23, 27): report(f'answer-time attention ({which} token), layer {L}', S)
# ---- 2. running count in the DeltaNet state / chunk-end residual (questions with >= 2 onsets), time partialled out within question
def resid(y, n):
    t = np.arange(n, dtype=float); A = np.c_[np.ones(n), t]; return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
RC = [r for r in rows if r['onsets'][-1] >= 2]
print('2. running count: questions with >= 2 onsets', len(RC), {g: sum(1 for r in RC if r['grp'] == g) for g in ('D2', 'right')})
def rc_probe(key, li, shuffle=False, other=False):
    X, y, g, qid = [], [], [], []; rg = np.random.default_rng(2)
    for r in RC:
        F_ = (other_feat(r, key) if other else r['z'][key])[:, li].astype(float); n = len(F_)
        yy = resid(r['onsets'].astype(float), n); yy = np.roll(yy, rg.integers(1, n)) if shuffle else yy
        F_ = F_ - np.c_[np.ones(n), np.arange(n)] @ np.linalg.lstsq(np.c_[np.ones(n), np.arange(n)], F_, rcond=None)[0]
        X.append(F_); y.append(yy); g += [r['video']] * n; qid += [r['id']] * n
    X = np.concatenate(X); y = np.concatenate(y); g = np.array(g); qid = np.array(qid); pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        sc = StandardScaler().fit(X[tr]); p = PCA(64, random_state=0).fit(sc.transform(X[tr]))
        pred[te] = Ridge(alpha=100.0).fit(p.transform(sc.transform(X[tr])), y[tr]).predict(p.transform(sc.transform(X[te])))
    res = {}
    for gname in ('D2', 'right', 'all'):
        m_ = np.isin(qid, [r['id'] for r in RC if gname == 'all' or r['grp'] == gname])
        if m_.sum() > 10: res[gname] = (int(len(np.unique(qid[m_]))), float(1 - ((y[m_] - pred[m_]) ** 2).sum() / ((y[m_]) ** 2).sum()), float(np.corrcoef(y[m_], pred[m_])[0, 1]))
    return res
if len(RC) >= 8:
    for key, layers in (('ds', [2, 8, 14, 20, 23]), ('end', [1, 3, 5, 7])):
        for li in layers:
            nm = (f'DeltaNet state, linear layer #{li}' if key == 'ds' else f'chunk-end residual, layer {FULL[li]}')
            a = rc_probe(key, li); s = rc_probe(key, li, shuffle=True); o = rc_probe(key, li, other=True)
            OUT.setdefault('running_count', {})[nm] = dict(own=a, shuffled=s, other_video=o)
            print('  %-36s own %s | shuffled %s | other-video %s' % (nm, a, s, o))
# ---- 3. logit lens of the clip run: formed then overwritten; prior pull (clip minus question only)
def mL(L, gt): L = np.asarray(L, float); return L[:, gt] - np.max(np.delete(L, gt, 1), 1)
LZ = []
for r in rows:
    ml = mL(r['lensC'], r['gt']); win = ml[16:30] > 0; formed = any(win[i] and win[i + 1] for i in range(len(win) - 1)); final = ml[-1] > 0
    mq = mL(r['lensQ'], r['gt']); LZ.append(dict(id=r['id'], video=r['video'], grp=r['grp'], kind=r['kind'], C_right=r['C_right'], formed=int(formed), final=int(final),
                                                pull=(ml - mq).tolist(), qpick_eq=int(np.argmax(r['lgC']) == np.argmax(r['lgQ']))))
for g in ('D2', 'right'):
    for kind in ('count_same_moment', 'count_repeated_over_time', 'ordinal_nth', None):
        X = [x for x in LZ if x['grp'] == g and (kind is None or x['kind'] == kind)]
        if len(X) < 3: continue
        W_ = [x for x in X if not x['final']]
        fo = boot_mean([x['formed'] for x in W_], [x['video'] for x in W_]) if len(W_) >= 3 else None
        pl = {L: boot_mean([x['pull'][L] for x in X], [x['video'] for x in X]) for L in (19, 23, 27, 31)}
        print(f'3. {g:5s} {str(kind):26s} n={len(X):3d} clip right {np.mean([x["C_right"] for x in X]):.2f}; clip wrong n={len(W_)} formed-then-overwritten {F3(fo) if fo else "-"};'
              f' wrong pick = question-only pick {sum(x["qpick_eq"] for x in W_)}/{len(W_)}; pull L19/23/27/31 ' + ' '.join('%.2f[%.2f,%.2f]' % pl[L] for L in (19, 23, 27, 31)))
OUT['lens'] = LZ
json.dump(OUT, open(f'{D}/an38c.json', 'w'), default=float)
with open(f'{D}/an38c_perq.csv', 'w', newline='') as fo:
    w = csv.writer(fo, lineterminator='\n'); w.writerow(['id', 'video', 'grp', 'kind', 'gt', 'C_right', 'Q_right', 'n_sec', 'pos_sec', 'onsets', 'terms', 'lens_formed_C', 'lens_final_C'])
    L2 = {x['id']: x for x in LZ}
    for r in rows: w.writerow([r['id'], r['video'], r['grp'], r['kind'], r['gt'], r['C_right'], r['Q_right'], len(r['lab']), int(r['lab'].sum()), int(r['onsets'][-1]), '|'.join(r['terms']), L2[r['id']]['formed'], L2[r['id']]['final']])
print('wrote', D)
