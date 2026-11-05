
import csv, collections, numpy as np
R=list(csv.DictReader(open('results/r60/an60_perq.csv')))
m=collections.defaultdict(dict); role={}
for r in R: m[r['id']][r['cond']]=float(r['margin']); role[r['id']]=r['role']
d1=[i for i in m if role[i]=='D1run']; ct=[i for i in m if role[i]=='ctlrun']
print('nD1',len(d1),'nctl',len(ct))
print('D1 none', np.mean([m[i]['none'] for i in d1]), 'D1 own clip', np.mean([m[i]['SRC_own'] for i in d1]))
print('D1 own15-19-23 minus rand', np.mean([m[i]['own_L15_19_23_all']-m[i]['rand_L15_19_23_all'] for i in d1]))
print('D1 all8 own-rand', np.mean([m[i]['own_all8_all']-m[i]['rand_all8_all'] for i in d1]))
print('ctl own15-19-23 minus none', np.mean([m[i]['own_L15_19_23_all']-m[i]['none'] for i in ct]))
