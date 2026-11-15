
import json, statistics as st
d = json.load(open('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/vript/streams.json'))
nc = [len(c) if isinstance(c, list) else 1 for o in d if o.get('split') == 'train' for c in o['clips']]
q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
print('element type of clips[i]:', type(d[0]['clips'][0]).__name__, '| first item type:', type(d[0]['clips'][0][0]).__name__ if isinstance(d[0]['clips'][0], list) else '-')
print('source clip captions per 30-s segment (train, n=%d): p10 %d median %d p90 %d mean %.2f; share with 1 clip %.3f; share with >=2 %.3f' % (len(nc), q(nc, .1), q(nc, .5), q(nc, .9), st.mean(nc), sum(x == 1 for x in nc)/len(nc), sum(x >= 2 for x in nc)/len(nc)))

