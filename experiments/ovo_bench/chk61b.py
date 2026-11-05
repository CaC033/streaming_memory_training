
import json, numpy as np
for p in range(4):
    a={}; b={}
    for l in open(f'results/r60/p{p}.jsonl'): d=json.loads(l); a[d['id']]=d
    for l in open(f'results/r61/p{p}.jsonl'): d=json.loads(l); b[d['id']]=d
    print(p, len(b), 'identical none', sum(a[i]['cond']['none']==b[i]['cond']['none'] for i in b), 'identical own clip', sum(a[i]['base']['own']==b[i]['base']['own'] for i in b),
      'median |diff| none', float(np.median([np.abs(np.array(a[i]['cond']['none'])-np.array(b[i]['cond']['none'])).max() for i in b])))
