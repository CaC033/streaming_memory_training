"""ovo-90 data plan (CPU). Streams: memory_splice/data/long_train.json (make_long.py: NExT-QA MC test-parquet videos, memory_splice
internal 'train' part, fillers 10-120 s, evidence video split in two halves around an interrupting filler). Each clip is laid out in
1-s chunks k < nC_v (nC_v from ovo-85's WeMM pass results/r85/wemm, the same decode as m80: frames at k+0, k+0.5 s); the evidence
video's halves are local chunks [0, nC_v//2) and [nC_v//2, nC_v). Segments = ovo-85 WeMM window vectors of each clip (nW = ceil(nC_v/30)
near-equal windows); a window's segment is written after the stream chunk that shows the window's last local chunk.
Questions per stream (20): the stream's own question + 19 from other clips of the stream, clips spread evenly over time, one random
NExT-QA MC question each; no (video, qid) is used twice; held-out streams are drawn first. Output results/r90/data.json."""
import json, math, random, numpy as np, pandas as pd, glob, collections
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MS = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice'
LT = json.load(open(f'{MS}/data/long_train.json')); mc = pd.read_parquet(f'{MS}/data/nextqa/MC/test-00000-of-00001.parquet'); mc['video'] = mc['video'].astype(str)
NCV, WIN = {}, collections.defaultdict(list)
for f in sorted(glob.glob(f'{B}/results/r85/wemm/part*.npz')):
    z = np.load(f)
    for v, n in zip(z['vids'], z['nC']): NCV[str(v)] = int(n)
    for j, (v, w) in enumerate(zip(z['win_vid'], z['win'])): WIN[str(v)].append((int(w[0]), int(w[1]), f, j))
QBY = collections.defaultdict(list)
for r in mc.itertuples(): QBY[r.video].append(r)
def layout(x):
    segs, k0, ev_seen = [], 0, 0
    for s in x['segments']:
        v = s['video']; n = NCV[v]
        if s['role'] == 'evidence':
            h = n // 2; a, b = (0, h) if ev_seen == 0 else (h, n); ev_seen += 1
        else: a, b = 0, n
        segs.append(dict(video=v, role=s['role'], la=a, lb=b, k0=k0, k1=k0 + (b - a))); k0 += b - a
    return segs, k0
cand = [i for i, x in enumerate(LT) if 900 <= x['total'] <= 1500 and all(s['video'] in NCV and s['video'] in WIN for s in x['segments'])]
R = random.Random(90); sel = R.sample(cand, 110); held, train = sel[:10], sel[10:]
used = set(); out = []
for split, idx in (('heldout', held), ('train', train)):
    for i in idx:
        x = LT[i]; segs, nC = layout(x); ev = x['qid'].split('_')[0]; qn = int(x['qid'].split('_')[1])
        wins = []
        for sg in segs:
            for (a, b, f, j) in WIN[sg['video']]:
                if b - 1 >= sg['la'] and b - 1 < sg['lb']:      # window ends inside this piece
                    wins.append(dict(video=sg['video'], win=[a, b], file=f.split('/')[-1], row=j, kend=sg['k0'] + (b - 1 - sg['la'])))
        wins.sort(key=lambda w: w['kend'])
        qs = []
        own = next(r for r in QBY[ev] if int(r.qid) == qn); qs.append((own, 'evidence')); used.add((ev, qn))
        fill = [sg for sg in segs if sg['role'] == 'filler']
        order = [fill[int(round(t))] for t in np.linspace(0, len(fill) - 1, min(len(fill), 40))]
        seen = set()
        for sg in order:
            if len(qs) >= 20: break
            if sg['video'] in seen: continue
            seen.add(sg['video']); pool = [r for r in QBY[sg['video']] if (sg['video'], int(r.qid)) not in used]
            if not pool: continue
            r = R.choice(pool); qs.append((r, 'filler')); used.add((sg['video'], int(r.qid)))
        Q = []
        for r, role in qs:
            sg = [s for s in segs if s['video'] == r.video]
            Q.append(dict(video=r.video, qid=int(r.qid), type=r.type, question=str(r.question).strip(), options=[str(getattr(r, f'a{j}')) for j in range(5)], gt=int(r.answer),
                          role=role, chunks=[[s['k0'], s['k1']] for s in sg], dist_end=nC - max(s['k1'] for s in sg)))
        out.append(dict(stream=i, split=split, qid=x['qid'], total=x['total'], nC=nC, segs=segs, wins=wins, questions=Q))
json.dump(out, open(f'{B}/results/r90/data.json', 'w'))
tr_clips = {s['video'] for o in out if o['split'] == 'train' for s in o['segs']}
hq = [q for o in out if o['split'] == 'heldout' for q in o['questions']]
print('candidates', len(cand), 'streams', len(out), 'train', len(train), 'heldout', len(held))
print('chunks mean %.0f [%d, %d]' % (np.mean([o['nC'] for o in out]), min(o['nC'] for o in out), max(o['nC'] for o in out)), 'windows mean %.1f [%d, %d]' % (np.mean([len(o['wins']) for o in out]), min(len(o['wins']) for o in out), max(len(o['wins']) for o in out)))
print('questions per stream', collections.Counter(len(o['questions']) for o in out).most_common(4), 'total q', sum(len(o['questions']) for o in out))
print('held-out questions whose clip also appears in a training stream: %d / %d' % (sum(q['video'] in tr_clips for q in hq), len(hq)))
print('question distance to stream end (s) mean %.0f' % np.mean([q['dist_end'] for o in out for q in o['questions']]))
print('types', collections.Counter(q['type'][0] for o in out for q in o['questions']))
