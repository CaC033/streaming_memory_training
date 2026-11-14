
import numpy as np, json
for f in ['results/r111/tiles/0hVAuvPAIzA.npz','results/r111/text/0hVAuvPAIzA.npz','results/r111/lvb/1FsiZgGZU70.att.npz']:
    z=np.load(f,allow_pickle=True); print(f,{k:(z[k].shape,str(z[k].dtype)) for k in z.files})
l=open('results/r111/lvb/1FsiZgGZU70.jsonl').readline(); d=json.loads(l); print({k:(v if not isinstance(v,(dict,list)) or len(str(v))<200 else type(v).__name__) for k,v in d.items()}); print(list(d.get('lg',{}).keys()))
for k,v in d.items():
    if isinstance(v,dict) and k!='lg': print(k, list(v.keys())[:30])
l=open('results/r112/run/bY4_F8J8HOM.jsonl').readline(); d=json.loads(l); print({k:(v if len(str(v))<200 else type(v).__name__) for k,v in d.items()}); 
for k,v in d.items():
    if isinstance(v,dict): print(k, list(v.keys())[:60])
import os; print(os.listdir('results/r108')[:30]); 

