import pandas as pd, json, numpy as np, os
X = os.environ['X']
bw = pd.read_parquet(f'{X}/data/ovo-annotations/backward/test-00000-of-00001.parquet')
m = {}
for t, g in bw.groupby('task'):
    for _, r in g.iterrows():
        c = g[g['video'] != r['video']]
        j = (c['realtime'] - r['realtime']).abs().idxmin()
        m[f"{r['id']}.mp4"] = f"{bw.loc[j, 'id']}.mp4"
json.dump(m, open(f'{X}/data/donor_map.json', 'w'))
d = [abs(bw.set_index('id').loc[int(k[:-4]), 'realtime'] - bw.set_index('id').loc[int(v[:-4]), 'realtime']) for k, v in m.items()]
print('donors', len(m), 'median |dt|', np.median(d), 'max', max(d))

