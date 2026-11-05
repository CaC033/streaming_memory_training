import json, os, random, hashlib
import pandas as pd
from decord import VideoReader, cpu
S = os.environ['S']; R = random.Random(0)
mc = pd.read_parquet(f'{S}/data/nextqa/MC/test-00000-of-00001.parquet')
VD = f'{S}/data/nextqa/NExTVideo'
def dur(v):
    vr = VideoReader(f'{VD}/{v}.mp4', ctx=cpu(0)); return len(vr) / vr.get_avg_fps()
vids = sorted(mc['video'].astype(str).unique())
split = {v: ('test' if int(hashlib.md5(v.encode()).hexdigest(), 16) % 10 < 3 else 'train') for v in vids}
D = {}
for v in vids:
    try: D[v] = dur(v)
    except Exception as e: print('bad', v, e)
json.dump(dict(split=split, dur=D), open(f'{S}/data/nextqa_meta.json', 'w'))
print('videos', len(D), 'test', sum(split[v] == 'test' for v in D), 'mean dur', round(sum(D.values()) / len(D), 1), 'max', round(max(D.values()), 1))
def make(split_name, n, post=480, out=None):
    pool = [v for v in D if split[v] == split_name and 10 <= D[v] <= 120]
    qs = mc[mc['video'].astype(str).isin(pool)]
    pick = qs.groupby('video', group_keys=False).apply(lambda g: g.sample(1, random_state=0)).sample(frac=1, random_state=0).head(n)
    samples = []
    for _, r in pick.iterrows():
        ev = str(r['video']); fillers = [v for v in pool if v != ev]
        def filler(sec):
            segs, t = [], 0.0
            while t < sec:
                f = R.choice(fillers); segs.append(dict(video=f, start=0.0, end=round(D[f], 2), role='filler')); t += D[f]
            return segs
        pre = filler(R.uniform(30, 90)); evs = [dict(video=ev, start=0.0, end=round(D[ev], 2), role='evidence')]; postf = filler(post)
        opts = [r[f'a{i}'] for i in range(5)]
        q = r['question'].strip().rstrip('?') + '?\n' + '\n'.join(f'({L}) {o}' for L, o in zip('ABCDE', opts))
        samples.append(dict(qid=f"{ev}_{r['qid']}", type=r['type'], question=q, answer='ABCDE'[int(r['answer'])], segments=pre + evs + postf))
    json.dump(samples, open(out, 'w')); print(split_name, len(samples), 'types', pd.Series([s['type'] for s in samples]).value_counts().to_dict())
make('test', 300, out=f'{S}/data/splice_test.json')

