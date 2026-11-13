"""ovo-85 prep: NExT-QA val questions (official val.csv) -> r80-style video records; split (200 val videos held out, seed 85)."""
import csv, json, os, numpy as np
from decord import VideoReader, cpu
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
ND = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/data/nextqa/NExTVideo'
OD = f'{B}/results/r85'; os.makedirs(OD, exist_ok=True)
rows = list(csv.DictReader(open(f'{OD}/nextqa_val.csv')))
byv = {}
for r in rows: byv.setdefault(r['video'], []).append(r)
V = []
for v in sorted(byv):
    vr = VideoReader(f'{ND}/{v}.mp4', ctx=cpu(0)); n = len(vr); fps = vr.get_avg_fps(); h, w = vr[0].shape[:2]
    qs = [dict(key=f"{v}_{r['qid']}", qid=int(r['qid']), type=r['type'], question=r['question'], answer=int(r['answer']), opts=[r[f'a{i}'] for i in range(5)]) for r in byv[v]]
    V.append(dict(video=v, n=n, fps=fps, dur=n / fps, w=w, h=h, qs=qs))
json.dump(V, open(f'{OD}/videos_val.json', 'w'))
T = json.load(open(f'{B}/results/r80/videos.json'))
rng = np.random.default_rng(85); vv = [x['video'] for x in V]; held = sorted(rng.choice(vv, 200, replace=False).tolist())
pool = sorted([x['video'] for x in T] + [v for v in vv if v not in set(held)])
rng2 = np.random.default_rng(850); dev = sorted(rng2.choice(pool, int(round(0.05 * len(pool))), replace=False).tolist())
train = [v for v in pool if v not in set(dev)]
rng3 = np.random.default_rng(851); order = rng3.permutation(train).tolist()   # nested subsets: first n of this order
json.dump(dict(held=held, dev=dev, train_order=order, test_videos=sorted(x['video'] for x in T), val_videos=vv), open(f'{OD}/split.json', 'w'))
nq = {x['video']: len(x['qs']) for x in V + T}
print('val videos', len(V), 'val q', sum(len(x['qs']) for x in V), 'held', len(held), 'held q', sum(nq[v] for v in held),
      'pool', len(pool), 'dev', len(dev), 'dev q', sum(nq[v] for v in dev), 'train', len(train), 'train q', sum(nq[v] for v in train))
print('val dur median', float(np.median([x['dur'] for x in V])), 'max', max(x['dur'] for x in V))
