import glob, json, numpy as np, csv
R = [r for f in sorted(glob.glob('results/lvb768_9b/*.json')) for r in json.load(open(f))['results']]
rng = np.random.default_rng(0)
for r in R:
    r['correct'] = int(int(np.argmax(r['logprobs'])) == 'ABCD'.index(r['answer'])); r['lp_true'] = r['logprobs']['ABCD'.index(r['answer'])]
    r['pos'] = r['b'] / r['duration']; r['len'] = r['b'] - r['a']
def ci(x):
    x = np.asarray(x, float); b = rng.choice(x, (5000, len(x))).mean(1); return round(x.mean(), 3), round(np.percentile(b, 2.5), 3), round(np.percentile(b, 97.5), 3)
rows = []
def add(group, name, sel):
    s = [r for r in R if sel(r)]
    if len(s) < 10: return
    m, lo, hi = ci([r['correct'] for r in s]); rows.append(dict(grouping=group, group=name, n=len(s), acc=m, lo=lo, hi=hi, mean_logprob_correct=round(float(np.mean([r['lp_true'] for r in s])), 3)))
add('all', 'all', lambda r: True)
for t in sorted({t for r in R for t in r['qtype']}): add('question type', t, lambda r, t=t: t in r['qtype'])
for lo_, hi_ in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]: add('evidence end position (fraction of video)', f'{lo_:.1f}-{min(hi_,1):.1f}', lambda r, a=lo_, b=hi_: a <= r['pos'] < b)
for lo_, hi_, nm in [(0, 5, '<=5 s'), (5, 30, '5-30 s'), (30, 120, '30-120 s'), (120, 600, '2-10 min'), (600, 1e9, '>10 min')]: add('evidence length', nm, lambda r, a=lo_, b=hi_: a <= r['len'] < b if a else r['len'] < b)
for v in sorted({r['vtype'] for r in R}): add('video category', v, lambda r, v=v: r['vtype'] == v)
for lo_, hi_, nm in [(0, 2700, '<45 min'), (2700, 4500, '45-75 min'), (4500, 1e9, '>75 min')]: add('video duration', nm, lambda r, a=lo_, b=hi_: a <= r['duration'] < b)
for r_ in rows: print(r_)
with open('results/lvb768_9b_summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
