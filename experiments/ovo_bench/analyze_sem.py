"""Analysis of ovo_stream7 semantic readings (results/lvb_sem). Paired video-cluster bootstrap (2000), a_only/b_only, per task,
stated-time subset, retrieval hit rates, attention share, confident-wrong subset. Writes results/lvb_sem_summary.json and prints tables."""
import json, glob, collections, math, sys
import numpy as np
F = sorted(glob.glob('results/lvb_sem/sem_store_use_M8192_*.jsonl'))
rows = {}
for f in F:
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r.get('kind') != 'q': continue
        rows[(r['id'], r['reading'])] = r          # last row per (id, reading)
ids = sorted({i for (i, rd) in rows if rd == 'main'})
R = collections.defaultdict(dict)
for (i, rd), r in rows.items():
    if i in set(ids): R[rd][i] = r
print('files', len(F), 'questions with main', len(ids))
vid = {i: R['main'][i]['video'] for i in ids}; task = {i: R['main'][i]['task'] for i in ids}
V = sorted(set(vid.values())); vix = {v: j for j, v in enumerate(V)}
rng = np.random.default_rng(0); BOOT = [rng.integers(0, len(V), len(V)) for _ in range(2000)]
def acc(rd, sub=None):
    s = [i for i in (sub or ids) if i in R[rd]]
    return 100 * np.mean([R[rd][i]['correct'] for i in s]), len(s)
def paired(a, b, sub=None):
    s = [i for i in (sub or ids) if i in R[a] and i in R[b]]
    d = np.array([R[a][i]['correct'] - R[b][i]['correct'] for i in s], float); g = np.array([vix[vid[i]] for i in s])
    sums = np.bincount(g, d, len(V)); cnts = np.bincount(g, None, len(V))
    bs = [sums[ix].sum() / max(1, cnts[ix].sum()) for ix in BOOT]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(a=a, b=b, n=len(s), diff=round(100 * d.mean(), 1), lo=round(100 * lo, 1), hi=round(100 * hi, 1), a_only=int((d > 0).sum()), b_only=int((d < 0).sum()))
def probs(r): x = np.array(r['logits'], float); e = np.exp(x - x.max()); return e / e.sum()
cw = [i for i in ids if not R['main'][i]['correct'] and (lambda p, r: p[r['pred']] - p[r['gt']])(probs(R['main'][i]), R['main'][i]) >= 0.3]
timed = [i for i in ids if R.get('boost_time', {}).get(i, {}).get('has_time')]
out = dict(n=len(ids), n_videos=len(V), confident_wrong=len(cw), stated_time=len(timed), acc={}, pairs=[], by_task={}, extra={})
names = sorted(R, key=lambda k: (k != 'main', k))
for rd in names:
    a, n = acc(rd); out['acc'][rd] = dict(acc=round(a, 1), n=n, n_read=round(float(np.mean([R[rd][i]['n_read'] for i in R[rd]])), 0))
P = [('cap_text', 'main'), ('cap_text_matched', 'main'), ('cap_text', 'cap_text_other'), ('cap_text', 'cap_text_rand'), ('cap_text_rand', 'main'), ('cap_text_other', 'main'),
     ('cap_kv', 'main'), ('cap_kv_matched', 'main'), ('cap_kv', 'cap_kv_other'), ('cap_kv_other', 'main'),
     ('fuse_text', 'main'), ('fuse_text_matched', 'main'), ('fuse_text', 'fuse_text_other'), ('text_alone', 'text_alone_other'),
     ('sdpa_ref', 'main'), ('logcount', 'sdpa_ref'), ('boost_tfidf3', 'sdpa_ref'), ('boost_rand3', 'sdpa_ref'), ('boost_tfidf3', 'boost_rand3'),
     ('boost_time', 'sdpa_ref'), ('boost_oracle', 'sdpa_ref'), ('cap_text', 'cap_kv')]
for a, b in P:
    if a in R and b in R: out['pairs'].append(dict(paired(a, b), subset='all'))
for a, b in [('boost_time', 'sdpa_ref'), ('boost_time', 'boost_tfidf3'), ('cap_text', 'main')]:
    if a in R and b in R and timed: out['pairs'].append(dict(paired(a, b, timed), subset='stated time'))
# confident-wrong is selected on main being wrong, so every reading can only gain there: always read it against its control on the same subset
for a, b in [('cap_text', 'main'), ('cap_text_rand', 'main'), ('cap_text_other', 'main'), ('cap_text', 'cap_text_rand'), ('cap_text_matched', 'main'), ('cap_kv', 'main'), ('cap_kv_other', 'main'),
             ('boost_oracle', 'sdpa_ref'), ('boost_tfidf3', 'sdpa_ref'), ('boost_rand3', 'sdpa_ref'), ('boost_tfidf3', 'boost_rand3'), ('logcount', 'sdpa_ref')]:
    if a in R and b in R and cw: out['pairs'].append(dict(paired(a, b, cw), subset='confident wrong'))
for t in sorted(set(task.values())):
    s = [i for i in ids if task[i] == t]
    out['by_task'][t] = {rd: round(acc(rd, s)[0], 1) for rd in ['main', 'cap_text', 'cap_text_matched', 'cap_kv', 'logcount', 'boost_tfidf3', 'boost_oracle', 'sdpa_ref'] if rd in R}
    out['by_task'][t]['n'] = len(s)
for rd in ['cap_text', 'cap_text_rand', 'boost_tfidf3', 'boost_rand3', 'boost_time']:
    if rd in R:
        h = [R[rd][i].get('hit') for i in R[rd] if R[rd][i].get('hit') is not None]
        out['extra'][rd] = dict(hit_rate=round(100 * np.mean(h), 1) if h else None,
                                mass=round(float(np.mean([R[rd][i].get('mass', 0) for i in R[rd]])), 4) if rd.startswith('boost') else None,
                                mass_ref=round(float(np.mean([R[rd][i].get('mass_ref', 0) for i in R[rd]])), 4) if rd.startswith('boost') else None)
for rd in ['cap_text', 'cap_text_other']:
    if rd in R: out['extra'][rd + '_n_text'] = round(float(np.mean([R[rd][i]['n_text'] for i in R[rd]])), 1)
if 'cap_text' in R:   # accuracy when retrieval hits vs misses the evidence
    for h in (0, 1):
        s = [i for i in ids if R['cap_text'][i].get('hit') == h]
        if s: out['pairs'].append(dict(paired('cap_text', 'main', s), subset=f'cap_text hit={h}'))
# ovo-03 consistency (store A main)
o3 = {}
for f in glob.glob('results/lvb_main/store_use_b0_M8192_p*.jsonl') + glob.glob('results/lvb_topup/store_use_b0_M8192_p*.jsonl'):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r.get('kind') == 'q' and r['reading'] == 'main': o3[r['id']] = r
s = [i for i in ids if i in o3]
out['extra']['ovo03_main_pred_agreement'] = round(100 * np.mean([o3[i]['pred'] == R['main'][i]['pred'] for i in s]), 1) if s else None
out['extra']['ovo03_acc_same_q'] = round(100 * np.mean([o3[i]['correct'] for i in s]), 1) if s else None
json.dump(out, open('results/lvb_sem_summary.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ['n', 'n_videos', 'confident_wrong', 'stated_time']}))
for rd, v in out['acc'].items(): print(f"{rd:20s} {v['acc']:5.1f} n={v['n']} read={v['n_read']:.0f}")
for p in out['pairs']: print(f"{p['subset']:18s} {p['a']:18s} - {p['b']:16s} {p['diff']:+5.1f} [{p['lo']:+5.1f}, {p['hi']:+5.1f}] {p['a_only']}/{p['b_only']} n={p['n']}")
print(json.dumps(out['extra'], ensure_ascii=False))
