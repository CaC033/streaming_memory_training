import glob, json, numpy as np
from collections import Counter
L = json.load(open('results/lvb_howmany_zoom_long_all.json'))
D = {r['uid']: r for r in json.load(open('results/lvb_howmany_zoom_dense.json'))}
B = {r['uid']: r for f in glob.glob('results/lvb768_9b/*.json') for r in json.load(open(f))['results']}
rng = np.random.default_rng(0)
ok = lambda lp, a: int(int(np.argmax(lp)) == 'ABCD'.index(a))
rows = []
for r in L:
    u, a, s = r['uid'], r['answer'], r['len'] + 4
    rows.append(dict(uid=u, len=r['len'], ans=a, uniform768=ok(B[u]['logprobs'], a), f512=ok(D[u]['2fps'], a), f1024=ok(r['every3'], a), f1536=ok(r['every2'], a), f3072=ok(r['all'], a),
        fps512=512 / s, fps1024=r['every3_frames'] / s, fps1536=r['every2_frames'] / s, fps3072=r['all_frames'] / s, tok3072=r['all_tokens'],
        p3072='ABCD'[int(np.argmax(r['all']))], lp_true512=D[u]['2fps']['ABCD'.index(a)], lp_true3072=r['all']['ABCD'.index(a)]))
def ci(x):
    x = np.asarray(x, float); b = rng.choice(x, (10000, len(x))).mean(1); return f"{x.mean():.3f} [{np.percentile(b,2.5):.2f},{np.percentile(b,97.5):.2f}]"
K = ['uniform768', 'f512', 'f1024', 'f1536', 'f3072']
def rep(name, rs):
    print(name, 'n', len(rs), ' | '.join(f"{k} {ci([r[k] for r in rs])}" for k in K), '| 3072-u768', ci([r['f3072'] - r['uniform768'] for r in rs]), '| 3072-512', ci([r['f3072'] - r['f512'] for r in rs]))
rep('all', rows)
med = np.median([r['len'] for r in rows])
rep(f'span<={med:.0f}s', [r for r in rows if r['len'] <= med]); rep(f'span>{med:.0f}s', [r for r in rows if r['len'] > med])
for k in ['fps512', 'fps1024', 'fps1536', 'fps3072']: print(k, 'median fps', round(float(np.median([r[k] for r in rows])), 3))
print('median tokens 3072', np.median([r['tok3072'] for r in rows]), 'max', max(r['tok3072'] for r in rows))
print('true-answer logprob mean 512', round(np.mean([r['lp_true512'] for r in rows]), 3), '3072', round(np.mean([r['lp_true3072'] for r in rows]), 3), 'diff', ci([r['lp_true3072'] - r['lp_true512'] for r in rows]))
print('answers', Counter(r['ans'] for r in rows), 'pred3072', Counter(r['p3072'] for r in rows))
json.dump(rows, open('results/lvb_howmany_zoom_long_rows.json', 'w'))

