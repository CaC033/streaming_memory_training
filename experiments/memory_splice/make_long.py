"""Long training streams for memory training (real NExT-QA train-split videos only; no black frames).
Each stream: pre-filler 1-5 min | evidence video first half | interrupting filler 30-120 s (1-3 videos) | evidence second half |
post-filler 10-50 min (real videos, no repeats inside a stream) | question at the end. Total ~15-60 min. Fillers 10-120 s."""
import json, os, random
import pandas as pd
S = os.environ['S']; R = random.Random(11)
mc = pd.read_parquet(f'{S}/data/nextqa/MC/test-00000-of-00001.parquet'); meta = json.load(open(f'{S}/data/nextqa_meta.json'))
split, D = meta['split'], meta['dur']
pool = [v for v in D if split[v] == 'train' and 10 <= D[v] <= 120]; evp = [v for v in pool if D[v] >= 32]
qs = mc[mc['video'].astype(str).isin(evp)].sample(frac=1, random_state=11)
def filler(sec, used):
    segs, t, tries = [], 0.0, 0
    while t < sec and tries < 10000:
        f = R.choice(pool); tries += 1
        if f in used: continue
        used.add(f); segs.append(dict(video=f, start=0.0, end=round(D[f], 2), role='filler')); t += D[f]
    return segs
res = []
for _, r in qs.iterrows():
    if len(res) >= 1500: break
    ev = str(r['video']); used = {ev}; h = round(D[ev] / 2, 2); post = R.uniform(600, 3000)
    pre = filler(R.uniform(60, 300), used); mid = filler(R.uniform(30, 120), used); tail = filler(post, used)
    opts = [r[f'a{i}'] for i in range(5)]
    q = r['question'].strip().rstrip('?') + '?\n' + '\n'.join(f'({L}) {o}' for L, o in zip('ABCDE', opts))
    segs = pre + [dict(video=ev, start=0.0, end=h, role='evidence')] + mid + [dict(video=ev, start=h, end=round(D[ev], 2), role='evidence')] + tail
    tot = sum(s['end'] - s['start'] for s in segs); dist = sum(s['end'] - s['start'] for s in tail)
    res.append(dict(qid=f"{ev}_{r['qid']}", type=r['type'], question=q, answer='ABCDE'[int(r['answer'])], post=round(dist, 1), total=round(tot, 1), interrupt=round(sum(s['end'] for s in mid), 1), segments=segs))
json.dump(res, open(f'{S}/data/long_train.json', 'w'))
import statistics as st
T = [x['total'] / 60 for x in res]; P = [x['post'] / 60 for x in res]
print('streams', len(res), 'evidence videos', len({x['qid'].split('_')[0] for x in res}), 'pool', len(pool),
      'total min mean %.1f [%.1f, %.1f]' % (st.mean(T), min(T), max(T)), 'question distance min mean %.1f [%.1f, %.1f]' % (st.mean(P), min(P), max(P)),
      'fillers per stream %.1f' % st.mean(sum(s['role'] == 'filler' for s in x['segments']) for x in res))
