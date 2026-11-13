"""ovo-104 data step 1 (CPU): pick the 600 longest Vript long videos whose zip is readable and whose captions are complete."""
import json, collections, numpy as np
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/vript'
zm = json.load(open(f'{D}/zipmap.json')); meta = json.load(open(f'{D}/vript_meta/vript_long_videos_meta.json'))
where = {}
for z, v in zm.items():
    if not v or v[0] is None or not isinstance(v[1], list): continue
    for name, nb in v[1]: where[name.rsplit('.', 1)[0]] = (int(z), name, nb)
cap = collections.defaultdict(int); ncl = {}; integ = {}
for l in open(f'{D}/vript_captions/vript_long_videos_captions.jsonl'):
    x = json.loads(l); v = x['meta']['video_id']; cap[v] += int(bool(x['caption'].get('content'))); ncl[v] = x['meta']['num_clips']; integ[v] = x['meta'].get('integrity')
ok = [v for v in where if v in meta and cap.get(v, 0) == ncl.get(v, -1) and integ.get(v)]
print('in readable zips', len(where), 'with meta+complete captions', len(ok))
dur = np.array([meta[v]['duration'] for v in ok]); print('duration min: pct 50/90/99/max', np.percentile(dur / 60, [50, 90, 99]).round(1), round(dur.max() / 60, 1))
ok.sort(key=lambda v: -meta[v]['duration']); sel = ok[:600]
d = np.array([meta[v]['duration'] for v in sel]); print('600 longest: hours', round(d.sum() / 3600, 1), 'GB', round(sum(where[v][2] for v in sel) / 1e9, 1), 'min/median/max min', round(d.min() / 60, 1), round(np.median(d) / 60, 1), round(d.max() / 60, 1))
print('clips per video median', np.median([ncl[v] for v in sel]), 'zips touched', len({where[v][0] for v in sel}))
rng = np.random.default_rng(104); val = set(rng.choice(sel, 30, replace=False).tolist())
out = [dict(vid=v, zip=where[v][0], member=where[v][1], bytes=where[v][2], duration=meta[v]['duration'], w=meta[v].get('width'), h=meta[v].get('height'), fps=meta[v].get('fps'), nclips=ncl[v], split='val' if v in val else 'train') for v in sel]
json.dump(out, open(f'{D}/sel600.json', 'w')); print('val', len(val))
