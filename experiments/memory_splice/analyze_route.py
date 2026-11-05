import json, glob, numpy as np
rng = np.random.default_rng(0)
for d in sorted(glob.glob('results/route_*')):
    R = {}
    for f in glob.glob(d + '/*.jsonl'):
        for l in open(f): x = json.loads(l); R.setdefault(x['qid'], x)
    if not R: continue
    rows = [r for x in R.values() for r in x['res'].values()]
    g = lambda k: [r[k] for r in rows if r.get(k) is not None]
    print(f"{d[8:]:28s} questions {len(R):3d} | evidence visits in same item {np.mean(g('visits_share_item')):.3f} | ARI vs source video {np.mean(g('ari')):.3f} | share of evidence item(s) chunks from evidence video {np.mean(g('ev_item_purity')):.3f} | items {np.mean(g('items')):.2f} | videos {np.mean(g('n_videos')):.1f} | evicted chunks {np.mean(g('n_evicted')):.1f}")
