import json, glob, numpy as np, collections
R = sum([json.load(open(f)) for f in sorted(glob.glob('results/kvres/part*.json'))], []); print('asks', len(R), 'streams', len({r['qid'] for r in R}))
E = collections.defaultdict(lambda: collections.defaultdict(list)); C = collections.defaultdict(lambda: collections.defaultdict(list))
for r in R:
    for li, sch in r['per_layer'].items():
        for k, (e, cv) in sch.items():
            if k.startswith('  ('): continue
            k2 = k.split(' (')[0] if k.startswith('all bytes') else k
            E[k2][int(li)].append(e); C[k2][int(li)].append(cv)
L = sorted({int(li) for r in R for li in r['per_layer']})
print(f"{'scheme':48s} " + ' '.join(f'L{li:<5d}' for li in L) + '  mean   | attention mass covered (mean)')
for k in E:
    m = [np.mean(E[k][li]) for li in L]; print(f'{k:48s} ' + ' '.join(f'{x:6.3f}' for x in m) + f'  {np.mean(m):.3f}  | {np.mean([np.mean(C[k][li]) for li in L]):.3f}')
