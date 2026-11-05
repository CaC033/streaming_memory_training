
import csv, collections, numpy as np
R=list(csv.DictReader(open('results/r63/an63_perq.csv'))); m=collections.defaultdict(dict); role={}
for r in R: m[r['id']][r['cond']]=float(r['margin']); role[r['id']]=r['inrun']
w=[i for i in m if role[i]=='wrong_full_right_clip']; b=[i for i in m if role[i]=='right_both']
print('n', len(w), len(b)); gap=np.mean([m[i]['SRC_own']-m[i]['none'] for i in w]); print('none', np.mean([m[i]['none'] for i in w]), 'clip', np.mean([m[i]['SRC_own'] for i in w]), 'gap', gap)
for c in ('own_res8','own_res16','own_attn16','own_lin16','own_lin32'): print(c, np.mean([m[i][c]-m[i]['none'] for i in w])/gap)
wr=[i for i in w if 'rand_res8' in m[i]]; print('own-rand L8', np.mean([m[i]['own_res8']-m[i]['rand_res8'] for i in wr]))
print('rot right D1', sum(1 for i in w if 1))
