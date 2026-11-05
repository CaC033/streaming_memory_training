
import csv, collections, numpy as np
R=list(csv.DictReader(open('results/r61/an61_perq.csv')))
m=collections.defaultdict(dict); role={}
for r in R: m[r['id']][r['cond']]=float(r['margin']); role[r['id']]=r['role']
w=[i for i in m if role[i]=='wrong_full_right_clip']; b=[i for i in m if role[i]=='right_both']
wr=[i for i in w if 'qkv_rand_L15_19_23' in m[i]]
print('n', len(w), len(b), len(wr))
print('none', np.mean([m[i]['none'] for i in w]), 'clip', np.mean([m[i]['SRC_own'] for i in w]))
print('both own - none L3', np.mean([m[i]['qkv_own_L15_19_23']-m[i]['none'] for i in wr]))
print('both own - both rand L3', np.mean([m[i]['qkv_own_L15_19_23']-m[i]['qkv_rand_L15_19_23'] for i in wr]))
print('interaction L3', np.mean([m[i]['qkv_own_L15_19_23']-m[i]['kv_own_L15_19_23']-m[i]['q_own_L15_19_23']+m[i]['none'] for i in wr]))
print('ctl both own - none L3', np.mean([m[i]['qkv_own_L15_19_23']-m[i]['none'] for i in b if 'qkv_rand_L15_19_23' in m[i]]))
# groups vs ovo-60
import json
r60={}
for p in range(4):
    for l in open(f'results/r60/p{p}.jsonl'): d=json.loads(l); r60[d['id']]=d
r61={}
for p in range(4):
    for l in open(f'results/r61/p{p}.jsonl'): d=json.loads(l); r61[d['id']]=d
same_none=sum(r60[i]['cond']['none']==r61[i]['cond']['none'] for i in r61); print('none scores identical to ovo-60', same_none, len(r61))
dif=[i for i in r61 if np.argmax(r60[i]['cond']['none'])!=np.argmax(r61[i]['cond']['none']) or np.argmax(r60[i]['base']['own'])!=np.argmax(r61[i]['base']['own'])]
print('answer changed vs ovo-60 (full or clip)', len(dif), dif)
print('max |none diff|', max(np.abs(np.array(r60[i]['cond']['none'])-np.array(r61[i]['cond']['none'])).max() for i in r61))
