import json, os, random
import pandas as pd
S = os.environ['S']; R = random.Random(1)
mc = pd.read_parquet(f'{S}/data/nextqa/MC/test-00000-of-00001.parquet'); meta = json.load(open(f'{S}/data/nextqa_meta.json'))
split, D = meta['split'], meta['dur']
pool = [v for v in D if split[v] == 'train' and 10 <= D[v] <= 120]
qs = mc[mc['video'].astype(str).isin(pool)].sample(frac=1, random_state=1)
def filler(sec, ex):
    segs, t = [], 0.0
    while t < sec:
        f = R.choice(pool)
        if f == ex: continue
        segs.append(dict(video=f, start=0.0, end=round(D[f], 2), role='filler')); t += D[f]
    return segs
out = []
for _, r in qs.iterrows():
    ev = str(r['video']); d = R.choice([90, 120, 180, 240, 360, 480])
    opts = [r[f'a{i}'] for i in range(5)]
    q = r['question'].strip().rstrip('?') + '?\n' + '\n'.join(f'({L}) {o}' for L, o in zip('ABCDE', opts))
    out.append(dict(qid=f"{ev}_{r['qid']}", type=r['type'], question=q, answer='ABCDE'[int(r['answer'])], post=d,
                    segments=filler(R.uniform(30, 90), ev) + [dict(video=ev, start=0.0, end=round(D[ev], 2), role='evidence')] + filler(d, ev)))
json.dump(out, open(f'{S}/data/splice_train.json', 'w'))
print('train samples', len(out), 'videos', len({o['qid'].split('_')[0] for o in out}), 'types', pd.Series([o['type'] for o in out]).value_counts().to_dict())

