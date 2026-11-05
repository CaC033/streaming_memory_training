
import torch,numpy as np
d=torch.load('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/lvb_kvcodec/k2FIFQIYBvA.pt',map_location='cpu',weights_only=False)
print(d.keys()); print('layers',d['layers'])
print('K',len(d['K']),d['K'][0].shape,d['K'][0].dtype)
print('V' in d, [ (k,type(d[k])) for k in d if k not in ('questions',)])
x=d['questions'][0]; print(x.keys()); print(type(x['q']), list(x['q'].keys()) if isinstance(x['q'],dict) else len(x['q']))
li=d['layers'][0]; print(x['q'][li].shape, len(x['qkv'][li]), [t.shape for t in x['qkv'][li]])

