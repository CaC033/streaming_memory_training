"""ovo-101 analysis (CPU). Prints all tables used in reports/101_2026-11-10_2b_headroom_checks.md.
Counts = questions answered right (argmax of the 4 letter scores == gt). Paired differences with 95% bootstrap CI (10,000 resamples of questions)."""
import os, sys, json, glob, ast, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MS = B.replace('ovo_bench', 'memory_splice')
RNG = np.random.default_rng(0); PARTS = sys.argv[1].split(':') if len(sys.argv) > 1 else ['ab', 'cos', 'probe']
Q = {int(json.loads(l)['id']): json.loads(l) for l in open(f'{B}/data/lvb_full_stream.jsonl')}
vids = json.load(open(f'{B}/data/qsel51.json'))['videos']
def load(d):
    R = {}
    for f in glob.glob(f'{B}/{d}/*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            if r['kind'] == 'q': R[int(r['id'])] = r
    return R
R100 = load('results/r100/s1lvb'); ids = sorted(R100); assert len(ids) == 314, len(ids)
gt = np.array([Q[i]['gt'] for i in ids]); task = np.array([Q[i]['task'] for i in ids])
def right(R, k): return np.array([float(np.argmax(R[i]['lg'][k]) == Q[i]['gt']) if (i in R and k in R[i]['lg']) else np.nan for i in ids])
base = right(R100, 'b1'); bw = base == 0
def ci(a, b, m=None):
    m = (~np.isnan(a)) & (~np.isnan(b)) if m is None else m & (~np.isnan(a)) & (~np.isnan(b)); d = a[m] - b[m]; n = len(d)
    bs = d[RNG.integers(0, n, (10000, n))].sum(1); return f'{int(d.sum()):+d} [{int(np.percentile(bs, 2.5)):+d}, {int(np.percentile(bs, 97.5)):+d}]'
def cnt(a, m=None): m = ~np.isnan(a) if m is None else m & ~np.isnan(a); return f'{int(a[m].sum())}/{int(m.sum())}'
if 'ab' in PARTS:
    R = load('results/r101/ab'); print('## (a)(b) questions with results', len(R), 'of 314')
    C = {'q-only, question at stream end (ovo-100)': right(R100, 'qonly'), 'q-only, question right after the prompt': right(R, 'qonly_text'),
         'full KV (ovo-100)': right(R100, 'full'), 'B1-like bounded (ovo-100)': base,
         'evidence clip 1 fps 320x240': right(R, 'ev1'), 'evidence clip 2 fps 448x336 (spans <= 120 s)': right(R, 'ev2')}
    NF = sorted({int(k[3:]) for i in R for k in R[i]['lg'] if k.startswith('uni')})
    for N in NF: C[f'uniform {N} frames over the whole video'] = right(R, f'uni{N}')
    print('| reading | right | minus B1-like (paired) | minus full KV (paired) | right on the 152 B1-like-wrong q |'); print('|---|---|---|---|---|')
    for k, a in C.items(): print(f'| {k} | {cnt(a)} | {ci(a, base)} | {ci(a, C["full KV (ovo-100)"])} | {cnt(a, bw)} |')
    ntok = {k: int(np.median([R[i]['ntok'][k] for i in R if k in R[i]['ntok']])) for k in ['ev1', 'ev2'] + [f'uni{N}' for N in NF]}
    print('median tokens in context:', ntok)
    # 9B raw-clip reference (ms-38) on the same questions
    EVO = {}
    for f in glob.glob(f'{MS}/results/lvb_evonly/p*.jsonl'):
        for l in open(f):
            e = json.loads(l); res = e['res'] if isinstance(e['res'], dict) else ast.literal_eval(e['res']); EVO[int(e['uid'])] = (res, 'ABCD'.index(e['answer']))
    def r9(key): return np.array([float(np.argmax(EVO[i][0][key]) == EVO[i][1]) if (i in EVO and key in EVO[i][0]) else np.nan for i in ids])
    q9, e19, e29 = r9('question only'), r9('evidence only, 1 fps, 320x240'), r9('evidence only, 2 fps, 448x336')
    m1 = ~np.isnan(e19); m2 = ~np.isnan(e29)
    print(f'\n## 9B vs 2B on the ms-38 subsets (1 fps: {int(m1.sum())} q; 2 fps: {int(m2.sum())} q)')
    print('| reading | 9B | 2B | 2B minus 9B (paired) |'); print('|---|---|---|---|')
    print(f'| q-only, question right after the prompt (1-fps subset) | {cnt(q9, m1)} | {cnt(C["q-only, question right after the prompt"], m1)} | {ci(C["q-only, question right after the prompt"], q9, m1)} |')
    print(f'| evidence clip 1 fps 320x240 | {cnt(e19, m1)} | {cnt(C["evidence clip 1 fps 320x240"], m1)} | {ci(C["evidence clip 1 fps 320x240"], e19, m1)} |')
    print(f'| evidence clip 2 fps 448x336 | {cnt(e29, m2)} | {cnt(C["evidence clip 2 fps 448x336 (spans <= 120 s)"], m2)} | {ci(C["evidence clip 2 fps 448x336 (spans <= 120 s)"], e29, m2)} |')
    print(f'| B1-like bounded 2B (1-fps subset) | - | {cnt(base, m1)} | - |')
    print('\n## by task type (right / n)')
    keys = ['B1-like bounded (ovo-100)', 'full KV (ovo-100)', 'evidence clip 1 fps 320x240'] + [f'uniform {N} frames over the whole video' for N in NF]
    print('| task | n | ' + ' | '.join(keys) + ' |'); print('|---|---|' + '---|' * len(keys))
    for t in sorted(set(task)):
        m = task == t; print(f'| {t} | {int(m.sum())} | ' + ' | '.join(str(int(np.nansum(C[k][m]))) for k in keys) + ' |')
    e1 = C['evidence clip 1 fps 320x240']
    print('\n## evidence clip 1 fps vs B1-like, per question: both right', int(((e1 == 1) & (base == 1)).sum()), '| clip only', int(((e1 == 1) & (base == 0)).sum()),
          '| B1-like only', int(((e1 == 0) & (base == 1)).sum()), '| neither', int(((e1 == 0) & (base == 0)).sum()))
    for N in NF:
        u = C[f'uniform {N} frames over the whole video']
        print(f'uniform {N} vs B1-like: both', int(((u == 1) & (base == 1)).sum()), '| uniform only', int(((u == 1) & (base == 0)).sum()), '| B1-like only', int(((u == 0) & (base == 1)).sum()), '| neither', int(((u == 0) & (base == 0)).sum()))
if 'cos' in PARTS:
    print('\n## (c) share of questions whose right option ranks first by cos(segment vector, question + option text)')
    D2 = pd.read_csv(f'{B}/results/r101/cos_perq_2b.csv').set_index('qid'); D9 = pd.read_csv(f'{B}/analysis_ovo94/answer_in_segment/cos_perq.csv').set_index('qid')
    cols = [('tbest_top', 'tile overlapping the evidence most'), ('thit_top', 'all tiles overlapping the evidence (mean)'), ('tfar_top', 'tiles > 30 s from the evidence (mean)'),
            ('toth_top', "other videos' tiles (mean)"), ('own2_top', 'whole evidence segment, one vector (2 fps)'), ('tvid_top', 'whole-video mean tile')]
    def tab(m, lab):
        mm = pd.Series(m, index=ids)
        print(f'\n{lab} (n={int(mm.sum())}; chance 25%)'); print('| vector | 2B | 9B |'); print('|---|---|---|')
        for c, l in cols:
            a = D2.loc[mm[mm].index, c]; b = D9.loc[mm[mm].index, c]; print(f'| {l} | {100 * a.mean():.1f}% | {100 * b.mean():.1f}% |')
        a = D2.loc[mm[mm].index]; print(f'| evidence best tile minus other-video tiles, 2B (points) | {100 * (a.tbest_top - a.toth_top).mean():+.1f} | {100 * (D9.loc[mm[mm].index].tbest_top - D9.loc[mm[mm].index].toth_top).mean():+.1f} |')
    tab(np.ones(len(ids), bool), 'all 314 q'); tab(bw, '152 q the 2B B1-like base gets wrong')
    print('\nby task type, 2B: tile overlapping the evidence most / other videos tiles / n')
    for t in sorted(set(task)):
        m = pd.Series(task == t, index=ids); a = D2.loc[m[m].index]; print(f'| {t} | {100 * a.tbest_top.mean():.1f}% | {100 * a.toth_top.mean():.1f}% | {int(m.sum())} |')
if 'probe' in PARTS:
    from sklearn.linear_model import LogisticRegression
    print('\n## (d) leave-one-video-out probe: per option, features minus their mean over the 4 options of the same question; pick the option with the highest score')
    def nrm(x): x = np.asarray(x, np.float32); return x / np.linalg.norm(x, axis=-1, keepdims=True)
    Dv = {v: dict(np.load(f'{B}/results/r101/r83v/v/{v}.npz')) for v in vids}; TALL = {v: nrm(Dv[v]['tile']) for v in vids}
    E, Oth, O, BS, VV = {}, {}, {}, {}, {}
    rg = np.random.default_rng(1)
    for v in vids:
        d = Dv[v]; tl = d['tiles']; others = [u for u in vids if u != v]
        for j, q in enumerate(d['qids']):
            q = int(q); ea, eb = float(Q[q]['ev_a']), float(Q[q]['ev_b']); hit = (tl[:, 0] <= eb) & (tl[:, 1] > ea)
            if not hit.any(): hit = np.zeros(len(tl), bool); hit[int(np.argmin(np.abs(tl.mean(1) - (ea + eb) / 2)))] = True
            E[q] = nrm(TALL[v][hit].mean(0)); u = others[rg.integers(len(others))]; Tu = TALL[u]
            Oth[q] = nrm(Tu[rg.choice(len(Tu), int(hit.sum()), replace=len(Tu) < hit.sum())].mean(0)); O[q] = nrm(d['tqo'][j]); VV[q] = v
            lg = np.array(R100[q]['lg']['b1'], np.float64); BS[q] = lg - np.logaddexp.reduce(lg)
    assert sorted(E) == ids
    def feats(src, use_cos, use_el, use_base):
        X = []
        for q in ids:
            f = []
            if use_cos: f.append((O[q] @ src[q])[:, None])
            if use_el: f.append(O[q] * src[q][None])
            if use_base: f.append(BS[q][:, None])
            f = np.concatenate(f, 1); X.append(f - f.mean(0, keepdims=True))
        return np.stack(X)   # (314, 4, d)
    def lovo(X, C):
        pred = np.zeros(len(ids), int); vq = np.array([VV[q] for q in ids])
        for v in vids:
            tr, te = vq != v, vq == v; Xt = X[tr].reshape(-1, X.shape[2]); yt = (np.arange(4)[None] == gt[tr][:, None]).reshape(-1)
            mu, sd = Xt.mean(0), Xt.std(0) + 1e-6; m = LogisticRegression(C=C, max_iter=3000).fit((Xt - mu) / sd, yt)
            pred[te] = m.decision_function(((X[te] - mu) / sd).reshape(-1, X.shape[2])).reshape(-1, 4).argmax(1)
        return (pred == gt).astype(float)
    CS = [0.001, 0.01, 0.1, 1.0]
    rows = [('base option score only', E, 0, 0, 1), ('base + cos, evidence tiles', E, 1, 0, 1), ('base + cos, other-video tiles', Oth, 1, 0, 1),
            ('base + cos + elementwise, evidence tiles', E, 1, 1, 1), ('base + cos + elementwise, other-video tiles', Oth, 1, 1, 1),
            ('cos + elementwise only (no base), evidence tiles', E, 1, 1, 0), ('cos + elementwise only (no base), other-video tiles', Oth, 1, 1, 0)]
    print('base argmax right:', int(base.sum()), '/ 314; on the 152 base-wrong: 0')
    print('| features | C | held-out right (314) | minus base argmax | right on the 152 base-wrong | lost from the 162 base-right |'); print('|---|---|---|---|---|---|')
    for lab, src, a, b, c in rows:
        X = feats(src, a, b, c)
        for C in (CS if b else [1.0]):
            r = lovo(X, C); print(f'| {lab} | {C} | {int(r.sum())} | {ci(r, base)} | {int(r[bw].sum())} | {int(((r == 0) & (base == 1)).sum())} |', flush=True)
    print('(C is the inverse regularisation strength; all C values are shown, none was picked on the test fold.)')
