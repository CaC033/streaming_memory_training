#!/usr/bin/env python3
"""Per-question x condition table at full precision for the 423 LVBench conditions with full 1114-question coverage.
Reads result files read-only with the same file selection and duplicate rules as ../recompute.py
(rule 'main': all *.jsonl except smoke/dummy/debug/_train/screen, later file wins; 'main_firstkept': first row wins).
Scores: first 4 option scores; p = softmax over the 4 (or the values themselves if they already form a probability vector)."""
import os, re, json, glob, gzip, csv, math, sys
import numpy as np, pandas as pd
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
OUT = E + '/memory_splice/analysis/crossexp_20261027/perq_correctness'
LET = 'ABCDEFGHIJ'
SIDE = re.compile(r'smoke|dummy|debug|_train\.jsonl|screen', re.I)
QS = [str(u) for u in json.load(open(f'{E}/memory_splice/data/qsets/lvb1114.json'))['uids']]
QSS = set(QS)
want = pd.read_csv(OUT + '/full_conditions.csv')   # dir, cond
WANT = {}
for d, c in zip(want.dir, want.cond): WANT.setdefault(d, set()).add(c)
def ans_idx(a):
    if isinstance(a, str) and len(a) == 1 and a.upper() in LET: return LET.index(a.upper())
    if isinstance(a, (int, float)): return int(a)
    if isinstance(a, str) and a.strip().lstrip('-').isdigit(): return int(a)
    return None
def is_scores(v): return isinstance(v, list) and len(v) >= 2 and all(isinstance(x, (int, float)) for x in v)
def flatten(res, prefix='', rep=False):
    for k, v in res.items():
        name = prefix + str(k)
        if isinstance(v, dict):
            if 'logits' in v and is_scores(v['logits']): yield name, v['logits']; continue
            yield from flatten(v, name + ' / ', rep)
        elif is_scores(v):
            if rep and str(k) not in ('logp', 'final'): continue
            yield name, v
def probs(v):
    v = [float(x) for x in v[:4]]
    if min(v) >= 0 and max(v) <= 1 and abs(sum(v) - 1) < 0.02: return np.array(v) / sum(v), 'prob'
    m = max(v); e = np.exp(np.array(v) - m); return e / e.sum(), 'log'
rows = []
def standard(dirname, rule, keep='last', rep=False):
    d = os.path.join(E, dirname)
    files = sorted(glob.glob(os.path.join(d, '*.jsonl')))
    files = [f for f in files if not SIDE.search(os.path.basename(f))]
    per = {}
    for f in files:
        for line in open(f, encoding='utf-8', errors='replace'):
            line = line.strip()
            if not line: continue
            try: r = json.loads(line)
            except Exception: continue
            if r.get('kind') not in (None, 'q'): continue
            key = r.get('uid', r.get('qid'))
            if key is None or not isinstance(r.get('res'), dict): continue
            key = str(key); a = ans_idx(r.get('answer'))
            if a is None: continue
            cc = {c: (v, a, os.path.basename(f)) for c, v in flatten(r['res'], rep=rep) if c in WANT[dirname]}
            if key in per and keep == 'first':
                for c, x in cc.items(): per[key].setdefault(c, x)
            elif key in per: per[key].update(cc)
            else: per[key] = cc
    for key, cc in per.items():
        if key not in QSS: continue
        for c, (v, a, fn) in cc.items():
            p, kind = probs(v); top = int(np.argmax(np.array([float(x) for x in v[:4]])))
            ps = np.sort(p)[::-1]
            rows.append((dirname, c, rule, key, a, repr(float(v[0])), repr(float(v[1])), repr(float(v[2])), repr(float(v[3])),
                         kind, int(top == a), float(p[a]), float(ps[0] - ps[1]), float(p[a] - max(p[j] for j in range(4) if j != a)), fn))
for dirname in sorted(WANT):
    if dirname.endswith('lvb768_9b') or dirname.endswith('.json'): continue
    standard(dirname, 'main', rep=dirname.endswith(('rep_flip', 'rep_ttt')))
    if dirname.endswith(('lvb_full', 'lvb_seg', 'lvb_route3')): standard(dirname, 'main_firstkept', keep='first')
    print(dirname, len(rows), flush=True)
for f in sorted(glob.glob(E + '/lvu_oracle_ecbench/results/lvb768_9b/*.json')):
    for r in json.load(open(f))['results']:
        v = r['logprobs']; a = ans_idx(r['answer']); key = str(r['uid'])
        if key not in QSS: continue
        p, kind = probs(v); top = int(np.argmax(np.array([float(x) for x in v[:4]]))); ps = np.sort(p)[::-1]
        rows.append(('lvu_oracle_ecbench/results/lvb768_9b', 'offline 768 uniform frames', 'main', key, a, repr(float(v[0])), repr(float(v[1])), repr(float(v[2])), repr(float(v[3])),
                     kind, int(top == a), float(p[a]), float(ps[0] - ps[1]), float(p[a] - max(p[j] for j in range(4) if j != a)), os.path.basename(f)))
for r in json.load(open(E + '/memory_splice/results/lvb_evonly_rows.json')):
    for k, v in r.items():
        if k in ('uid', 'video', 'span', 'qtype', 'count') or v is None: continue
        if k in WANT.get('memory_splice/results/lvb_evonly_rows.json', ()) and str(r['uid']) in QSS:
            rows.append(('memory_splice/results/lvb_evonly_rows.json', k, 'main', str(r['uid']), -1, '', '', '', '', 'binary', int(float(v)), float('nan'), float('nan'), float('nan'), 'lvb_evonly_rows.json'))
cols = ['dir', 'cond', 'rule', 'uid', 'answer_idx', 's0', 's1', 's2', 's3', 'score_kind', 'correct', 'p_correct', 'margin_top2', 'margin_correct_vs_best_other', 'source_file']
df = pd.DataFrame(rows, columns=cols)
df.to_csv(OUT + '/perq_cond_fullprec.csv.gz', index=False, compression='gzip')
print('rows', len(df), df.groupby(['dir', 'cond', 'rule']).ngroups, df.score_kind.value_counts().to_dict())
# compact local-transfer matrices (float64, lossless for derived values)
main = df[df.rule == 'main'].copy(); main['dc'] = main.dir + ' || ' + main.cond
conds = sorted(main.dc.unique())
P = main.pivot(index='uid', columns='dc', values='p_correct').reindex(index=QS, columns=conds)
M = main.pivot(index='uid', columns='dc', values='margin_top2').reindex(index=QS, columns=conds)
C = main.pivot(index='uid', columns='dc', values='correct').reindex(index=QS, columns=conds)
fk = df[df.rule == 'main_firstkept'].copy(); fk['dc'] = fk.dir + ' || ' + fk.cond
fconds = sorted(fk.dc.unique())
CF = fk.pivot(index='uid', columns='dc', values='correct').reindex(index=QS, columns=fconds)
PF = fk.pivot(index='uid', columns='dc', values='p_correct').reindex(index=QS, columns=fconds)
np.savez_compressed(OUT + '/mats.npz', uids=np.array(QS), conds=np.array(conds), P=P.values, M=M.values, C=C.values.astype(float),
                    fconds=np.array(fconds), CF=CF.values.astype(float), PF=PF.values)
print('mats', P.shape, 'nan C', int(np.isnan(C.values.astype(float)).sum()), os.path.getsize(OUT + '/mats.npz'))

