
import json, os, random
import pandas as pd
S = os.environ['S']; R = random.Random(7)
mc = pd.read_parquet(f'{S}/data/nextqa/MC/test-00000-of-00001.parquet'); meta = json.load(open(f'{S}/data/nextqa_meta.json'))
split, D = meta['split'], meta['dur']
def make(name, n, posts, out, one_per_video):
    pool = [v for v in D if split[v] == name and 10 <= D[v] <= 120]
    evp = [v for v in pool if D[v] >= 32]
    qs = mc[mc['video'].astype(str).isin(evp)]
    if one_per_video: qs = qs.groupby('video', group_keys=False).apply(lambda g: g.sample(min(2, len(g)), random_state=0))
    qs = qs.sample(frac=1, random_state=7).head(n)
    def filler(sec, ex):
        segs, t = [], 0.0
        while t < sec:
            f = R.choice(pool)
            if f in ex: continue
            segs.append(dict(video=f, start=0.0, end=round(D[f], 2), role='filler')); t += D[f]
        return segs
    res = []
    for _, r in qs.iterrows():
        ev = str(r['video']); d = R.choice(posts); h = round(D[ev] / 2, 2)
        it = R.choice([v for v in pool if v != ev and D[v] >= 30]); il = round(min(D[it], R.uniform(30, 60)), 2)
        opts = [r[f'a{i}'] for i in range(5)]
        q = r['question'].strip().rstrip('?') + '?\n' + '\n'.join(f'({L}) {o}' for L, o in zip('ABCDE', opts))
        segs = filler(R.uniform(30, 90), {ev, it}) + [dict(video=ev, start=0.0, end=h, role='evidence'), dict(video=it, start=0.0, end=il, role='filler'),
                dict(video=ev, start=h, end=round(D[ev], 2), role='evidence')] + filler(d, {ev, it})
        res.append(dict(qid=f"{ev}_{r['qid']}", type=r['type'], question=q, answer='ABCDE'[int(r['answer'])], post=d, interrupt=il, segments=segs))
    json.dump(res, open(f'{S}/data/{out}', 'w'))
    print(out, len(res), 'videos', len({o['qid'].split('_')[0] for o in res}), 'mean ev dur %.1f' % (sum(D[o['qid'].split('_')[0]] for o in res) / len(res)))
make('test', 300, [480], 'interrupt_test.json', True)
make('train', 100000, [90, 120, 180, 240], 'interrupt_train.json', False)
