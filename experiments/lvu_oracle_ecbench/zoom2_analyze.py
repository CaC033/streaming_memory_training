
import glob, json, numpy as np
Z = {r['uid']: r for r in json.load(open('results/lvb_howmany_zoom.json'))}
D = {r['uid']: r for r in json.load(open('results/lvb_howmany_zoom_dense.json'))}
B = {r['uid']: r for f in glob.glob('results/lvb768_9b/*.json') for r in json.load(open(f))['results']}
rng = np.random.default_rng(0)
def ok(lp, a): return int(int(np.argmax(lp)) == 'ABCD'.index(a))
rows = []
for u, d in D.items():
    a = d['answer']
    rows.append(dict(uid=u, len=d['len'], uniform768=ok(B[u]['logprobs'], a), zoom32=ok(Z[u]['zoom_448'], a), fps1=ok(d['1fps'], a), fps2=ok(d['2fps'], a),
                     f1=d['1fps_frames'], f2=d['2fps_frames'], tok2=d['2fps_tokens'], ans=a, pred2='ABCD'[int(np.argmax(d['2fps']))]))
def ci(x):
    x = np.asarray(x, float); b = rng.choice(x, (10000, len(x))).mean(1); return f"{x.mean():.3f} [{np.percentile(b,2.5):.2f},{np.percentile(b,97.5):.2f}]"
def rep(name, rs):
    if len(rs) < 5: print(name, 'n', len(rs)); return
    print(f"{name} n={len(rs)} | u768 {ci([r['uniform768'] for r in rs])} | z32 {ci([r['zoom32'] for r in rs])} | 1fps {ci([r['fps1'] for r in rs])} | 2fps {ci([r['fps2'] for r in rs])} | 2fps-u768 {ci([r['fps2']-r['uniform768'] for r in rs])} | 2fps-z32 {ci([r['fps2']-r['zoom32'] for r in rs])}")
rep('all', rows)
rep('30-120s', [r for r in rows if r['len'] <= 120]); rep('2-10min', [r for r in rows if 120 < r['len'] <= 600]); rep('>10min', [r for r in rows if r['len'] > 600])
rep('2fps not capped', [r for r in rows if r['f2'] < 512]); rep('2fps capped', [r for r in rows if r['f2'] >= 512])
print('median len', np.median([r['len'] for r in rows]), 'median frames 1/2fps', np.median([r['f1'] for r in rows]), np.median([r['f2'] for r in rows]), 'median tok 2fps', np.median([r['tok2'] for r in rows]))
from collections import Counter
print('answer dist', Counter(r['ans'] for r in rows), 'pred2 dist', Counter(r['pred2'] for r in rows))
json.dump(rows, open('results/lvb_howmany_zoom_dense_rows.json','w'))

