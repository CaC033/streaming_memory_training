"""ovo-106 data: VideoMarathon (HF jylins/videomarathon, data/train-00000-of-00001.parquet) questions on the 77 Vript videos we already have
(matched by the YouTube ID in URL against data/vript/sel600.json). Multiple choice: stem before '\\nOptions:', options 'X. text', gt = letter of
the answer 'X. ...'; the closing line 'Indicate your choice by stating the letter and the full option.' is dropped (the LVBench answer
instruction is used instead). Open questions: question + answer text. Split by video: validation = 10 videos, preferring videos whose
excerpts were not in the ovo-104 warm-up training streams (first 150 train streams), seed 106. nC = number of 1-s chunks of the 2-fps
transcode (data/vript/v2). Output data/vmarathon/qa77.json."""
import pandas as pd, json, re, numpy as np, collections
from decord import VideoReader, cpu
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data'
d = pd.read_pickle(f'{D}/vmarathon/vript77.pkl'); sel = {x['vid']: x for x in json.load(open(f'{D}/vript/sel600.json'))}
ST = json.load(open(f'{D}/vript/streams.json')); warm = {sg['video'] for o in [o for o in ST if o['split'] == 'train'][:150] for sg in o['segs']}
OPT = re.compile(r'^([A-Z])\.\s*(.*)$'); bad = collections.Counter(); V = {}
for r in d.itertuples():
    q = dict(id=r.id, type=r.question_type, fmt=r.fmt)
    if r.fmt == 'mc':
        stem, _, rest = r.question.partition('\nOptions:')
        lines = [l.strip() for l in rest.strip().split('\n') if l.strip()]; opts = []
        for l in lines:
            m = OPT.match(l)
            if m: opts.append((m.group(1), m.group(2).strip()))
        letters = [a for a, _ in opts]; m = OPT.match(r.answer.strip())
        if not opts or letters != [chr(65 + i) for i in range(len(opts))] or not m or m.group(1) not in letters: bad['mc_parse'] += 1; continue
        q.update(question=stem.strip(), options=[o for _, o in opts], gt=letters.index(m.group(1)))
    else: q.update(question=r.question.strip(), answer=r.answer.strip())
    V.setdefault(r.yid, []).append(q)
vids = sorted(V); rng = np.random.default_rng(106)
cold = [v for v in vids if v not in warm]; hot = [v for v in vids if v in warm]; rng.shuffle(cold); rng.shuffle(hot)
val = (cold + hot)[:10]; out = []
for v in vids:
    vr = VideoReader(f'{D}/vript/v2/{v}.mp4', ctx=cpu(0)); n = len(vr)
    out.append(dict(vid=v, duration=sel[v]['duration'], nframes_v2=n, nC=n // 2, split='val' if v in val else 'train', in_warmup=v in warm, questions=V[v]))
json.dump(out, open(f'{D}/vmarathon/qa77.json', 'w'))
nq = collections.Counter((o['split'], q['fmt']) for o in out for q in o['questions']); print('questions', dict(nq), 'parse failures', dict(bad))
print('options per mc', collections.Counter(len(q['options']) for o in out for q in o['questions'] if q['fmt'] == 'mc'), 'gt letters', collections.Counter(q['gt'] for o in out for q in o['questions'] if q['fmt'] == 'mc'))
print('videos train/val', sum(o['split'] == 'train' for o in out), sum(o['split'] == 'val' for o in out), 'val not in warm-up', sum(o['split'] == 'val' and not o['in_warmup'] for o in out), 'videos not in warm-up', len(cold))
print('minutes train/val', round(sum(o['nC'] for o in out if o['split'] == 'train') / 60), round(sum(o['nC'] for o in out if o['split'] == 'val') / 60), 'nC max', max(o['nC'] for o in out), 'nC vs meta duration max |d| s', max(abs(o['nC'] - o['duration']) for o in out))
