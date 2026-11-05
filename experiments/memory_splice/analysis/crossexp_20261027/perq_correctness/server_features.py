#!/usr/bin/env python3
"""Per-question features that need server-side data (read-only):
(1) evidence chunks from caption chunk_times (16 s), (2) caption word overlap of answer vs distractors,
(3) evidence share in the bounded visual stores of ucache/<video>.pt (tok = most-used tokens, grp = grouped representatives)."""
import json, re, os, collections
import numpy as np, torch
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
OUT = E + '/memory_splice/analysis/crossexp_20261027/perq_correctness'
STOP = set("""a an the of to in on at by for with from and or but is are was were be been being this that these those it its as into onto over under
up down out off than then there here what which who whom whose when where why how do does did done has have had having not no yes he she they them his her
their him i you we our your my me us very more most some any all each both few many much other another such only own same so too can will just about after
before during while again further once video appears shown show shows person man woman people one two first second last""".split())
def words(s): return [w for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in STOP and len(w) > 1]
def opts(q):
    parts = re.split(r'\n\(([A-D])\)\s*', q)
    stem = parts[0]; o = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    return stem, [o.get(L, '') for L in 'ABCD']
Q = [json.loads(l) for l in open(E + '/lvu_oracle_ecbench/data/lvb_mcq76.jsonl')]
byv = collections.defaultdict(list)
for q in Q: byv[q['video']].append(q)
rows = []
for v, qs in sorted(byv.items()):
    cap = json.load(open(f'{E}/memory_splice/results/lvb_cap/{v}.json'))
    ct, caps = cap['chunk_times'], cap['captions']
    capw = [set(words(c)) for c in caps]
    allw = set().union(*capw)
    st = {}
    fn = f'{E}/memory_splice/results/ucache/{v}.pt'
    if os.path.exists(fn):
        d = torch.load(fn, map_location='cpu', mmap=True, weights_only=False)
        for s in ('tok', 'grp'):
            st[s + '_chunk'] = d[s]['chunk'].numpy().astype(int); st[s + '_count'] = d[s]['count'].numpy().astype(float)
        st['mp'] = int(d.get('mp', -1)); del d
    n = len(ct)
    for q in qs:
        a, b = float(q['a']), float(q['b'])
        ev = [i for i, t in enumerate(ct) if t[0] <= b and t[1] >= a]
        evs = set(ev)
        stem, op = opts(q['question']); ai = 'ABCD'.index(q['answer'])
        stemw = set(words(stem))
        evw = set().union(*[capw[i] for i in ev]) if ev else set()
        def ov(text, pool):
            w = set(words(text)) - stemw
            return (len(w & pool) / len(w)) if w else np.nan
        ans_ev = ov(op[ai], evw); dis_ev = np.nanmean([ov(op[j], evw) for j in range(4) if j != ai]) if ev else np.nan
        ans_all = ov(op[ai], allw); dis_all = np.nanmean([ov(op[j], allw) for j in range(4) if j != ai])
        # unique words: answer words not in any distractor
        uw = set(words(op[ai])) - stemw - set().union(*[set(words(op[j])) for j in range(4) if j != ai])
        r = dict(uid=str(q['uid']), video=v, n_chunks_video=n, n_ev_chunks=len(ev), ev_first_chunk=min(ev) if ev else -1,
                 ev_last_chunk=max(ev) if ev else -1, ev_in_window=int(any(i >= n - 5 for i in ev)),
                 cap_ans_overlap_ev=ans_ev, cap_dis_overlap_ev=dis_ev, cap_ans_overlap_all=ans_all, cap_dis_overlap_all=dis_all,
                 n_ans_unique_words=len(uw), cap_ans_unique_in_ev=(len(uw & evw) / len(uw)) if (uw and ev) else np.nan)
        if st:
            for s in ('tok', 'grp'):
                ch, cnt = st[s + '_chunk'], st[s + '_count']
                m = np.isin(ch, list(evs)) if ev else np.zeros(len(ch), bool)
                r[s + '_n'] = len(ch); r[s + '_ev_entries'] = int(m.sum()); r[s + '_ev_share'] = float(m.mean())
                r[s + '_ev_share_countw'] = float(cnt[m].sum() / cnt.sum()) if cnt.sum() > 0 else np.nan
                r[s + '_ev_chunks_present'] = len(set(ch[m].tolist()))
                r[s + '_ev_enrich'] = float(m.mean() / (len(ev) / n)) if ev else np.nan
                r[s + '_max_chunk'] = int(ch.max())
            r['mp'] = st['mp']
        rows.append(r)
    print(v, len(rows), flush=True)
import pandas as pd
pd.DataFrame(rows).to_csv(OUT + '/server_features.csv', index=False)
print('done', len(rows))
