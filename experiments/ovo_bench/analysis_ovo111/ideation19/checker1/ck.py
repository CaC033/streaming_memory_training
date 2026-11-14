
import torch
for f in ['results/r111/train/val_step0.pt','results/r111/train/val_step150.pt']:
    sd=torch.load(f,map_location='cpu',weights_only=False)
    print(f,type(sd), list(sd.keys())[:20] if isinstance(sd,dict) else '')
    for k,v in sd.items():
        if isinstance(v,dict):
            for k2,v2 in list(v.items())[:40]:
                print('  ',k,k2, tuple(v2.shape) if hasattr(v2,'shape') else (v2 if not isinstance(v2,(dict,list)) else type(v2)))
        else: print(' ',k, tuple(v.shape) if hasattr(v,'shape') else str(v)[:200])

