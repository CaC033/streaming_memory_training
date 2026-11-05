import torch
d = torch.load('results/lab/bf.pt', weights_only=False)
print(list(d.keys()))
for k, v in d.items():
    print(k, type(v).__name__, len(v) if hasattr(v, '__len__') else v)
    x = v[0] if isinstance(v, list) and v else None
    if isinstance(x, dict): print('  ', {a: (tuple(b.shape) if hasattr(b, 'shape') else (type(b).__name__, len(b) if hasattr(b, '__len__') else b)) for a, b in x.items()})
    elif x is not None: print('  ', type(x).__name__, getattr(x, 'shape', None))
