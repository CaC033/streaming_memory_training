
import csv, collections, numpy as np
R=list(csv.DictReader(open('results/r64/an64_perq.csv'))); m=collections.defaultdict(dict); role={}
for r in R: m[r['id']][r['cond']]=float(r['margin']); role[r['id']]=r['inrun']
L=[i for i in m if role[i]=='lost']; B=[i for i in m if role[i]=='both_right']
gap=np.mean([m[i]['F']-m[i]['a'] for i in L]); print('n', len(L), len(B), 'A', np.mean([m[i]['a'] for i in L]), 'F', np.mean([m[i]['F'] for i in L]), 'gap', gap)
for c in ('c','d','e','f'): print(c, np.mean([m[i][c]-m[i]['a'] for i in L])/gap)
print('d-c', np.mean([m[i]['d']-m[i]['c'] for i in L]), 'ctl d-c', np.mean([m[i]['d']-m[i]['c'] for i in B]))
Lb=[i for i in L if 'b' in m[i]]; print('b-a', len(Lb), np.mean([m[i]['b']-m[i]['a'] for i in Lb]))
