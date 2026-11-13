import pandas as pd, json, re, collections
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data'
d = pd.read_parquet(f'{D}/vmarathon/data/train-00000-of-00001.parquet', columns=['video', 'data_source', 'answer', 'question_type', 'id', 'question', 'URL'])
sel = {x['vid']: x for x in json.load(open(f'{D}/vript/sel600.json'))}
d['yid'] = d.URL.str.extract(r'(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})')[0]; d = d[d.yid.isin(sel)].copy(); print(d.shape, d.yid.nunique())
d['fmt'] = d.question_type.str.split('/').str[-1]; print(d.fmt.value_counts().to_dict()); print(d.question_type.value_counts().head(30).to_dict()); print(d.data_source.value_counts().to_dict())
for f in d.fmt.unique():
    r = d[d.fmt == f].iloc[0]; print('----', f, '| Q:', r.question[:600], '| A:', r.answer[:300], '| video:', r.video)
dur = [sel[v]['duration'] / 60 for v in d.yid.unique()]; import numpy as np; print('minutes', np.percentile(dur, [0, 50, 100]).round(1), 'total h', round(sum(dur) / 60, 1))
print('split of these videos in ovo-104', collections.Counter(sel[v]['split'] for v in d.yid.unique()))
d.to_pickle(f'{D}/vmarathon/vript77.pkl')
