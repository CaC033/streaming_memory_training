import json, os, re, random
import pandas as pd, numpy as np
X = os.environ['X']; E = os.environ['E']
Q = [json.loads(l) for l in open(f'{E}/data/lvb_mcq76.jsonl')]
R = random.Random(0); byv = {}
for q in Q: byv.setdefault(q['video'], []).append(q)
pick = []
for v, qs in sorted(byv.items()):
    R.shuffle(qs); pick += qs[:4]
pick = pick[:300]
rows, meta = [], {}
os.makedirs(f'{X}/data/lvb_videos', exist_ok=True)
for i, q in enumerate(pick):
    lines = q['question'].split('\n'); stem = lines[0]; opts = [re.sub(r'^\([A-D]\)\s*', '', l) for l in lines[1:] if re.match(r'^\([A-D]\)', l)]
    assert len(opts) == 4, q['uid']
    rows.append(dict(id=i, task='LVB', video=q['video'], realtime=float(q['duration']), question=stem, answer=opts['ABCD'.index(q['answer'])], options=opts, gt='ABCD'.index(q['answer'])))
    meta[i] = dict(uid=q['uid'], video=q['video'], a=q['a'], b=q['b'], duration=q['duration'], qtype=q['qtype'], vtype=q['vtype'])
    dst = f'{X}/data/lvb_videos/{i}.mp4'
    if not os.path.islink(dst): os.symlink(f"{E}/data/videos_raw/{q['video']}.mp4", dst)
root = f'{X}/data/lvb-annotations'
for sp in ['backward', 'realtime', 'forward']: os.makedirs(f'{root}/{sp}', exist_ok=True)
pd.DataFrame(rows).to_parquet(f'{root}/backward/test-00000-of-00001.parquet')
for sp in ['realtime', 'forward']:
    os.system(f'cp {X}/data/ovo-annotations/{sp}/test-00000-of-00001.parquet {root}/{sp}/')
json.dump(meta, open(f'{X}/data/lvb_meta.json', 'w'))
df = pd.DataFrame(rows); m = {}
for _, r in df.iterrows():
    cand = df[df.video != r.video]; j = (cand.realtime - r.realtime).abs().idxmin(); m[f'{r.id}.mp4'] = f'{df.loc[j, "id"]}.mp4'
json.dump(m, open(f'{X}/data/lvb_donor_map.json', 'w'))
d = [abs(df.set_index('id').loc[int(k[:-4]), 'realtime'] - df.set_index('id').loc[int(v[:-4]), 'realtime']) for k, v in m.items()]
print('questions', len(rows), 'videos', df.video.nunique(), 'median donor |dt| s', np.median(d), 'max', max(d))

