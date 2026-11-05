import json, glob, numpy as np
L = 'ABCDE'; rng = np.random.default_rng(0); R = {}
for f in sorted(glob.glob('results/evdiag/part*.jsonl')):
    for l in open(f): x = json.loads(l); R.setdefault(x['qid'], x)
C = ['full KV', 'window only', 'raw 512', 'raw 1024', 'raw 512 from evidence chunks only', 'all evidence tokens', 'raw 512 + all evidence tokens']
pos = [(q, d) for q in R for d in R[q]['res']]
ok = lambda q, d, c: float(int(np.argmax(R[q]['res'][d][c])) == L.index(R[q]['answer']))
def show(sel, name):
    print(f'== {name}: positions {len(sel)}')
    for c in C: print(f'   {c:40s} {np.mean([ok(q, d, c) for q, d in sel]):.3f}')
def boot(a, b, sel):
    v = np.array([ok(q, d, a) - ok(q, d, b) for q, d in sel]); bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    return f'{v.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
print('questions', len(R))
show(pos, 'all')
ev_out = [(q, d) for q, d in pos if R[q]['res'][d]['n']['ev_in_window'] == 0]; show(ev_out, 'evidence fully out of window')
gap = [(q, d) for q, d in ev_out if ok(q, d, 'full KV') == 1 and ok(q, d, 'raw 512') == 0]; show(gap, 'evidence out of window, full KV right, raw 512 wrong')
for a, b in [('raw 512 from evidence chunks only', 'raw 512'), ('all evidence tokens', 'raw 512'), ('raw 512 + all evidence tokens', 'raw 512'), ('full KV', 'raw 512 + all evidence tokens'), ('raw 1024', 'raw 512')]:
    print(f'{a} minus {b} (evidence out of window): {boot(a, b, ev_out)}')
n = [R[q]['res'][d]['n'] for q, d in ev_out]
fr = np.array([x['ev_tokens_in_raw512'] for x in n]) / 512; fr2 = np.array([x['ev_tokens_in_raw1024'] for x in n]) / 1024
print('share of raw 512 from evidence chunks: mean %.3f median %.3f; raw 1024 %.3f; evidence chunks share of stream chunks ~ see below' % (fr.mean(), np.median(fr), fr2.mean()))
print('mean evidence tokens available %.0f' % np.mean([x['all_ev_tokens'] for x in n]))
for d in ['120', '240', '480']:
    sel = [(q, dd) for q, dd in ev_out if dd == d]
    if sel: print(d, 's:', ' '.join(f'{c}={np.mean([ok(q, x, c) for q, x in sel]):.3f}' for c in C), 'n', len(sel))
import csv
with open('results/evdiag_summary.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['subset', 'positions'] + C)
    for name, sel in [('all', pos), ('evidence out of window', ev_out), ('gap: full right, raw512 wrong', gap)]:
        w.writerow([name, len(sel)] + [round(float(np.mean([ok(q, d, c) for q, d in sel])), 4) if sel else '' for c in C])
