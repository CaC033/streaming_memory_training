"""ovo-80 prep: NExT-QA test MC -> results/r80/videos.json (per video: duration, fps, frame count, size, questions)."""
import glob, json, numpy as np, pandas as pd
from decord import VideoReader, cpu
ND = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/data/nextqa'
df = pd.read_parquet(glob.glob(f'{ND}/MC/*.parquet')[0])
out = []
for v, g in df.groupby('video', sort=True):
    vr = VideoReader(f'{ND}/NExTVideo/{v}.mp4', ctx=cpu(0)); n = len(vr); fps = float(vr.get_avg_fps()); h, w = vr[0].shape[:2]
    qs = [dict(key=f'{v}_{int(r.qid)}', qid=int(r.qid), type=r.type, question=r.question, answer=int(r.answer), opts=[getattr(r, f'a{i}') for i in range(5)]) for r in g.itertuples()]
    out.append(dict(video=str(v), n=n, fps=fps, dur=n / fps, w=int(w), h=int(h), qs=qs))
json.dump(out, open('results/r80/videos.json', 'w'))
d = np.array([x['dur'] for x in out]); print('videos', len(out), 'questions', sum(len(x['qs']) for x in out), 'dur median', round(float(np.median(d)), 1), 'max', round(float(d.max()), 1))

