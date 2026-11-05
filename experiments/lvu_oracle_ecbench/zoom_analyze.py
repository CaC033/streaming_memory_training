import glob, json, re, numpy as np
Z = {r['uid']: r for r in json.load(open('results/lvb_howmany_zoom.json'))}
B = {r['uid']: r for f in glob.glob('results/lvb768_9b/*.json') for r in json.load(open(f))['results']}
Q = {q['uid']: q for q in json.load(open('data/lvb_howmany.json'))}
rng = np.random.default_rng(0)
def ok(lp, ans): return int(int(np.argmax(lp)) == 'ABCD'.index(ans))
rows = []
for u, z in Z.items():
    q = Q[u]; t = q['question'].split('\n')[0]
    rows.append(dict(uid=u, base=ok(B[u]['logprobs'], z['answer']), z896=ok(z['zoom_896'], z['answer']), z448=ok(z['zoom_448'], z['answer']), len=q['b'] - q['a'],
                     ts=bool(re.search(r'\d{1,2}:\d{2}', t)), nf=z['n_frames'], tok896=z['zoom_896_tokens']))
def ci(x):
    x = np.asarray(x, float); b = rng.choice(x, (10000, len(x))).mean(1); return round(x.mean(), 3), round(np.percentile(b, 2.5), 3), round(np.percentile(b, 97.5), 3)
def report(name, rs):
    if len(rs) < 5: return
    print(f'{name} (n={len(rs)}): uniform768 {ci([r["base"] for r in rs])} | zoom 448 {ci([r["z448"] for r in rs])} | zoom 896 {ci([r["z896"] for r in rs])} | zoom896-uniform {ci([r["z896"]-r["base"] for r in rs])} | 896-448 {ci([r["z896"]-r["z448"] for r in rs])}')
report('all', rows)
report('evidence <=5 s', [r for r in rows if r['len'] <= 5]); report('evidence 5-30 s', [r for r in rows if 5 < r['len'] <= 30]); report('evidence >30 s', [r for r in rows if r['len'] > 30])
report('question states a time', [r for r in rows if r['ts']]); report('no time in question', [r for r in rows if not r['ts']])
print('median zoom frames', np.median([r['nf'] for r in rows]), 'median zoom tokens (896)', np.median([r['tok896'] for r in rows]))
json.dump(rows, open('results/lvb_howmany_zoom_rows.json', 'w'))
