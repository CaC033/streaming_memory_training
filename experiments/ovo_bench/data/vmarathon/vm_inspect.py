import pandas as pd, json, re, collections
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data'
d = pd.read_parquet(f'{D}/vmarathon/data/train-00000-of-00001.parquet'); print(d.shape); print(list(d.columns))
for c_ in d.columns: print(c_, '|', str(d.iloc[0][c_])[:400])
sel = {x['vid'] for x in json.load(open(f'{D}/vript/sel600.json'))}
def yid(s):
    m = re.search(r'(?:v=|youtu\.be/|/shorts/)([A-Za-z0-9_-]{11})', str(s)); return m.group(1) if m else None
for c_ in d.columns:
    if d[c_].astype(str).str.contains('youtu').any():
        ids = d[c_].map(yid); hit = ids.isin(sel); print('column', c_, 'rows matched', int(hit.sum()), 'videos', ids[hit].nunique())
