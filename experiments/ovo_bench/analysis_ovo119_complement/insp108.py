
import json, glob, csv, numpy as np
rng = np.random.default_rng(0)
def load(f): return {r['id']: r for r in (json.loads(l) for l in open(f)) if r.get('kind') == 'q'}
D = {}
for f in sorted(glob.glob('results/r113/lvb/*.jsonl')): D.update(load(f))
S = load('results/r118/eval/L_final_lvb.jsonl')
rows = list(csv.DictReader(open('results/r108/a108_perq.csv')))
print('COLS', list(rows[0].keys())); print('ROW0', {k: rows[0][k] for k in list(rows[0].keys())[:30]})
print('n rows', len(rows), 'storages', sorted(set(r.get('storage', r.get('store', '')) for r in rows))[:10], 'sets', sorted(set(r.get('set', r.get('track', '')) for r in rows))[:10])
