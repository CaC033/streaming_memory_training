"""Analysis for the fork-encoded caption memory run (lvb_forkcap.py step 1 gate arms, lvb_forkread.py step 2).
Pre-registered criteria (ideation run 5 report v2, evolved method 1; decisions only on the complete 1114-question set, video bootstrap).
Gate (text-only): Q91 = questions where, in ms-56, the text stream alone (own) was right and visual + store + own caption KV was wrong.
  Idea 2 continues only if 'own caption KV + other-video text state' keeps < 0.70 accuracy on Q91 (state carries content).
Idea 1, fork caption KV: kill if any: K1 fork - text-pass caption KV < +0.015 or CI lb <= 0; K2 fork - whole other video < +0.02;
  K3 fork - store 8192 (byte-matched) <= 0; K4 whole other video - visual + store < -0.010.
Idea 2, caption state (lambda and layer set chosen on one fold, evaluated on the other): kill if any: K1 own state - fork < +0.010 or CI lb <= 0;
  K2 own state - other-video state < +0.010 or CI lb <= 0; K4 other-video state - fork < -0.010 or whole other memory - visual + store < -0.010;
  K5 own state - whole other memory < +0.02. K3 (own caption state - own text-pass state <= 0) is a fallback rule, not a kill."""
import sys, json, glob, os, copy
import numpy as np
sys.path.insert(0, '../tools'); from evalkit import Run
QS = 'lvb1114'
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
ALLV = sorted({json.loads(l)['video'] for l in open(f'{E}/lvb_mcq76.jsonl')}); FOLD = {v: i % 2 for i, v in enumerate(ALLV)}
L = 'ABCD'; pr = lambda v: L[int(np.argmax(v))]
out = {}
def P(*a): print(*a, flush=True)
# ---------------- gate
g = Run('results/lvb_forkcap', QS); g.coverage()
ms = Run('results/lvb_textstream', QS)
Q91 = [u for u in ms.expected if u in ms.rows and pr(ms.rows[u]['res']['text stream alone, own']) == ms.rows[u]['answer'] and pr(ms.rows[u]['res']['visual + store + own caption KV']) != ms.rows[u]['answer']]
Q119 = [u for u in ms.expected if u in ms.rows and pr(ms.rows[u]['res']['text stream alone, own']) == ms.rows[u]['answer'] and pr(ms.rows[u]['res']['visual + store']) != ms.rows[u]['answer']]
P('Q91', len(Q91), 'Q119', len(Q119))
gate = {}
for c in g.conds:
    gate[c] = {'all': g.acc(c)}
    for nm, S in [('Q91', Q91), ('Q119', Q119)]:
        vals = [pr(g.rows[u]['res'][c]) == g.rows[u]['answer'] for u in S if u in g.rows]
        gate[c][nm] = float(np.mean(vals)) if len(vals) == len(S) else f'incomplete {len(vals)}/{len(S)}'
    P(f"{c:40s} all {gate[c]['all'] if isinstance(gate[c]['all'], str) else round(gate[c]['all'], 3)}  Q91 {gate[c]['Q91']}  Q119 {gate[c]['Q119']}")
agree = [pr(g.rows[u]['res']['text own']) == pr(ms.rows[u]['res']['text stream alone, own']) for u in g.expected if u in g.rows and u in ms.rows]
P('replication: text own agrees with ms-56 on', sum(agree), '/', len(agree))
for a, b in [('text own', 'text other'), ('text own', 'text own KV + other state'), ('text own', 'text own KV + zero state'), ('text own state, no caption KV', 'text other state, no caption KV'), ('text own KV + other state', 'text other')]: g.diff(a, b)
sw = gate.get('text own KV + other state', {}).get('Q91')
out['gate'] = dict(Q91=len(Q91), swap_acc_Q91=sw, idea2_continues=(isinstance(sw, float) and sw < 0.70), arms=gate)
P('GATE: idea 2 continues' if out['gate']['idea2_continues'] else 'GATE: idea 2 stops (content survives the state swap)', sw)
if not os.path.exists('results/lvb_forkread') or not glob.glob('results/lvb_forkread/p*.jsonl'):
    json.dump(out, open('results/lvb_forkcap_summary.json', 'w'), indent=1); sys.exit(0)
# ---------------- step 2
r = Run('results/lvb_forkread', QS); r.coverage()
A = lambda c: r.acc(c)
base = ['visual + store', '+ text-pass caption KV', '+ text-pass caption KV, other captions', '+ fork caption KV', '+ fork caption KV, other captions in own fork',
        '+ fork caption KV, whole other video', '+ fork caption KV at text-pass positions', 'visual + store 8192', '+ retrieved caption text']
for c in base: P(f'{c:55s} {A(c)}')
D = {}
def d(a, b, k): D[k] = r.diff(a, b, k); return D[k]
d('+ text-pass caption KV', 'visual + store', 'ms-56 replication: text-pass caption KV - visual + store')
d('+ text-pass caption KV', '+ text-pass caption KV, other captions', 'ms-56 replication: text-pass own - other captions')
k1 = d('+ fork caption KV', '+ text-pass caption KV', 'idea 1 K1: fork - text-pass caption KV')
k2 = d('+ fork caption KV', '+ fork caption KV, whole other video', 'idea 1 K2: fork - whole other video')
d('+ fork caption KV', '+ fork caption KV, other captions in own fork', 'idea 1 control: fork - other captions in own fork')
k3 = d('+ fork caption KV', 'visual + store 8192', 'idea 1 K3: fork - store 8192 (byte-matched)')
k4 = d('+ fork caption KV, whole other video', 'visual + store', 'idea 1 K4: whole other video - visual + store')
d('+ fork caption KV', '+ fork caption KV at text-pass positions', 'which part: fork - fork at text-pass positions')
d('+ fork caption KV at text-pass positions', '+ text-pass caption KV', 'which part: fork at text-pass positions - text-pass')
d('+ fork caption KV', '+ retrieved caption text', 'fork - retrieved caption text (reference)')
d('+ fork caption KV', 'visual + store', 'fork - visual + store')
kill1 = [n for n, ok in [('K1', k1['diff'] >= 0.015 and k1['ci'][0] > 0), ('K2', k2['diff'] >= 0.02), ('K3', k3['diff'] > 0), ('K4', k4['diff'] >= -0.010)] if not ok]
P('IDEA 1:', 'PASS' if not kill1 else 'KILLED by ' + ', '.join(kill1))
# cross-fitted state arms
SETS = [f'{lam} {s}' for lam in ['0.25', '0.5', '1.0'] for s in ['all', 'low', 'high']]
def cfit(prefix_sel, prefixes, name):
    """choose the setting on one fold by the accuracy of arm prefix_sel, apply to the other fold for every arm in prefixes"""
    ch = {}
    for f in [0, 1]:
        us = [u for u in r.expected if FOLD[r.rows[u]['video']] == f]
        sc = {s: np.mean([pr(r.rows[u]['res'][f'+ fork caption KV + {prefix_sel} {s}']) == r.rows[u]['answer'] for u in us]) for s in SETS}
        ch[f] = max(SETS, key=sc.get); P(f'  {name}: fold {f} best {ch[f]} ({sc[ch[f]]:.3f})')
    for u in r.expected:
        f = FOLD[r.rows[u]['video']]; s = ch[1 - f]
        for p in prefixes: r.rows[u]['res'][f'cross-fitted: {p}'] = r.rows[u]['res'][f'+ fork caption KV + {p} {s}']
    return ch
ch_cap = cfit('own caption state', ['own caption state', 'other-video caption state', 'whole other memory: other fork KV + other caption state'], 'caption state')
ch_txt = cfit('own text-pass state', ['own text-pass state'], 'text-pass state')
for c in ['cross-fitted: own caption state', 'cross-fitted: other-video caption state', 'cross-fitted: whole other memory: other fork KV + other caption state', 'cross-fitted: own text-pass state', '+ fork caption KV + own caption state 0.25 all, not de-meaned']: P(f'{c:70s} {A(c)}')
s1 = d('cross-fitted: own caption state', '+ fork caption KV', 'idea 2 K1: own caption state - fork')
s2 = d('cross-fitted: own caption state', 'cross-fitted: other-video caption state', 'idea 2 K2: own - other-video caption state')
s3 = d('cross-fitted: own caption state', 'cross-fitted: own text-pass state', 'idea 2 K3 (fallback rule): own caption state - own text-pass state')
s4a = d('cross-fitted: other-video caption state', '+ fork caption KV', 'idea 2 K4a: other-video state - fork')
s4b = d('cross-fitted: whole other memory: other fork KV + other caption state', 'visual + store', 'idea 2 K4b: whole other memory - visual + store')
s5 = d('cross-fitted: own caption state', 'cross-fitted: whole other memory: other fork KV + other caption state', 'idea 2 K5: own - whole other memory')
d('cross-fitted: own caption state', '+ retrieved caption text', 'idea 2 vs retrieved caption text (reference)')
d('cross-fitted: own text-pass state', '+ fork caption KV', 'text-pass state - fork')
kill2 = [n for n, ok in [('K1', s1['diff'] >= 0.010 and s1['ci'][0] > 0), ('K2', s2['diff'] >= 0.010 and s2['ci'][0] > 0), ('K4', s4a['diff'] >= -0.010 and s4b['diff'] >= -0.010), ('K5', s5['diff'] >= 0.02)] if not ok]
P('IDEA 2:', 'PASS' if not kill2 else 'KILLED by ' + ', '.join(kill2), '| K3 fallback:', 'caption state better' if s3['diff'] > 0 else 'text-pass state not worse')
# per question type
QT = {}
for u in r.expected:
    for t in r.rows[u].get('qtype') or []: QT.setdefault(t, []).append(u)
for t, us in sorted(QT.items()):
    row = {c: float(np.mean([pr(r.rows[u]['res'][c]) == r.rows[u]['answer'] for u in us])) for c in ['visual + store', '+ text-pass caption KV', '+ fork caption KV', 'cross-fitted: own caption state', '+ retrieved caption text']}
    P(f'{t:28s} n={len(us):4d} ' + ' '.join(f'{v:.3f}' for v in row.values()))
out.update(acc={c: A(c) for c in r.conds}, diffs=D, idea1_kills=kill1, idea2_kills=kill2, choice_caption=ch_cap, choice_text=ch_txt)
json.dump(out, open('results/lvb_forkcap_summary.json', 'w'), indent=1, default=str)

