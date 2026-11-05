import json, glob
out = json.load(open('results/lvb_howmany_zoom_long.json'))
for f in sorted(glob.glob('results/zoom_long_parts/part*.json')): out += json.load(open(f))
u = [r['uid'] for r in out]; assert len(u) == len(set(u)), 'dup'
json.dump(out, open('results/lvb_howmany_zoom_long_all.json', 'w')); print('merged', len(out), 'none', sum(r[k] is None for r in out for k in ['every3','every2','all']))

